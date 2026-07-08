import math
import re
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gate_embedding import (
    QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM,
    Qwen3VLEmbeddingImageEncoder,
    SCNN_EMBEDDING_DIM,
    SCNNImageEncoder,
)


QWEN3_VL_EMBEDDING_2B_SOURCE = "qwen3_vl_embedding_2b"
SCNN_GATE_SOURCE = "scnn"


def _set_module_by_name(root_module: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parent = root_module
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _gate_hidden_dim(input_dim: int) -> int:
    return max(1, int(input_dim))


def _is_target_linear_module(module_name: str, module: nn.Module, target_modules: str) -> bool:
    if not module_name or not isinstance(module, nn.Linear):
        return False
    normalized_target = str(target_modules).strip().lower()
    if normalized_target == "all-linear":
        return True
    pattern = str(target_modules).strip()
    try:
        if re.compile(pattern).search(module_name) is not None:
            return True
    except re.error:
        pass

    literal_tokens = [token.strip() for token in re.split(r"[|,]", pattern) if token.strip()]
    return any(token in module_name for token in literal_tokens)


def _normalize_gate_feature_source(value: str) -> str:
    entries = [item.strip().lower() for item in str(value).split(",") if item.strip()]
    if not entries:
        raise ValueError("gate_feature_source must not be empty")
    valid = {"no_lora", "shared_only", QWEN3_VL_EMBEDDING_2B_SOURCE, SCNN_GATE_SOURCE}
    invalid = [item for item in entries if item not in valid]
    if invalid:
        raise ValueError(
            f"Invalid gate_feature_source={value}. Expected a comma-separated subset of no_lora,shared_only,{QWEN3_VL_EMBEDDING_2B_SOURCE},{SCNN_GATE_SOURCE}"
        )
    normalized_entries: List[str] = []
    for item in entries:
        if item not in normalized_entries:
            normalized_entries.append(item)
    return ",".join(normalized_entries)


def _normalize_gate_eval_source(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in {"no_lora", "shared_only", QWEN3_VL_EMBEDDING_2B_SOURCE, SCNN_GATE_SOURCE}:
        raise ValueError(
            f"Invalid gate_eval_source={value}. Expected no_lora|shared_only|{QWEN3_VL_EMBEDDING_2B_SOURCE}|{SCNN_GATE_SOURCE}"
        )
    return normalized


class MultiAdapterLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        adapter_names: List[str],
        current_adapter: str,
        r: int,
        lora_scaling: float,
        train_adapter: bool = True,
        trainable_adapters: Optional[Set[str]] = None,
        accumulate_all: bool = False,
        use_adapter_scalars: bool = False,
        trainable_scalar_adapters: Optional[Set[str]] = None,
        alpha_init: float = 1.0,
        active_adapters_provider=None,
        adapters_enabled_provider=None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")

        self.base_layer = base_layer
        self.adapter_names = list(adapter_names)
        self.current_adapter = current_adapter
        self.r = int(r)
        self.lora_scaling = float(lora_scaling)
        self.scaling = self.lora_scaling
        self.train_adapter = bool(train_adapter)
        self.trainable_adapters = set(trainable_adapters) if trainable_adapters is not None else None
        self.accumulate_all = bool(accumulate_all)
        self.use_adapter_scalars = bool(use_adapter_scalars)
        self.trainable_scalar_adapters = set(trainable_scalar_adapters) if trainable_scalar_adapters is not None else None
        self.alpha_init = float(alpha_init)
        self.active_adapters_provider = active_adapters_provider
        self.adapters_enabled_provider = adapters_enabled_provider

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.adapter_alpha = nn.ParameterDict()

        for adapter_name in self.adapter_names:
            is_trainable = self._should_train_adapter(adapter_name)
            self._create_adapter(adapter_name, trainable=is_trainable)

    def _should_train_adapter(self, adapter_name: str) -> bool:
        if not self.train_adapter:
            return False
        if self.trainable_adapters is None:
            return adapter_name == self.current_adapter
        return adapter_name in self.trainable_adapters

    def _should_train_scalar(self, adapter_name: str) -> bool:
        if not self.use_adapter_scalars:
            return False
        if not self.train_adapter:
            return False
        if self.trainable_scalar_adapters is None:
            return True
        return adapter_name in self.trainable_scalar_adapters

    def _create_adapter(self, adapter_name: str, trainable: bool) -> None:
        weight = self.base_layer.weight
        a_param = nn.Parameter(torch.empty(self.r, self.base_layer.in_features, dtype=weight.dtype, device=weight.device))
        b_param = nn.Parameter(torch.zeros(self.base_layer.out_features, self.r, dtype=weight.dtype, device=weight.device))

        nn.init.kaiming_uniform_(a_param, a=math.sqrt(5))
        nn.init.zeros_(b_param)
        a_param.requires_grad = trainable
        b_param.requires_grad = trainable

        self.lora_A[adapter_name] = a_param
        self.lora_B[adapter_name] = b_param
        if self.use_adapter_scalars:
            alpha_param = nn.Parameter(torch.full((1,), self.alpha_init, dtype=torch.float32, device=weight.device))
            alpha_param.requires_grad = self._should_train_scalar(adapter_name)
            self.adapter_alpha[adapter_name] = alpha_param

    def export_adapter_state(self) -> Dict[str, Dict[str, torch.Tensor]]:
        state = {}
        for adapter_name in self.adapter_names:
            adapter_state = {
                "lora_A": self.lora_A[adapter_name].detach().cpu(),
                "lora_B": self.lora_B[adapter_name].detach().cpu(),
            }
            if adapter_name in self.adapter_alpha:
                adapter_state["alpha"] = self.adapter_alpha[adapter_name].detach().cpu()
            state[adapter_name] = adapter_state
        return state

    def load_adapter_state(self, adapter_name: str, adapter_state: Dict[str, torch.Tensor]) -> None:
        self.lora_A[adapter_name].data.copy_(adapter_state["lora_A"].to(device=self.lora_A[adapter_name].device, dtype=self.lora_A[adapter_name].dtype))
        self.lora_B[adapter_name].data.copy_(adapter_state["lora_B"].to(device=self.lora_B[adapter_name].device, dtype=self.lora_B[adapter_name].dtype))
        if "alpha" in adapter_state and adapter_name in self.adapter_alpha:
            self.adapter_alpha[adapter_name].data.copy_(
                adapter_state["alpha"].to(device=self.adapter_alpha[adapter_name].device, dtype=self.adapter_alpha[adapter_name].dtype)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        adapters_enabled = True if self.adapters_enabled_provider is None else bool(self.adapters_enabled_provider())
        if not adapters_enabled:
            return result

        if self.active_adapters_provider is not None:
            active_adapters = list(self.active_adapters_provider())
        elif self.accumulate_all:
            active_adapters = self.adapter_names
        else:
            active_adapters = [self.current_adapter]

        for adapter_name in active_adapters:
            lora_hidden = F.linear(x, self.lora_A[adapter_name])
            delta = F.linear(lora_hidden, self.lora_B[adapter_name])
            scale = self.scaling
            if adapter_name in self.adapter_alpha:
                scale = scale * self.adapter_alpha[adapter_name].to(device=x.device, dtype=x.dtype)
            result = result + delta * scale

        return result


class ContinualLoRABackbone(nn.Module):
    def __init__(self, base_model: nn.Module, cfg):
        super().__init__()
        if not cfg.target_modules:
            raise ValueError("`target_modules` must be provided when LoRA is enabled.")

        self.base_model = base_model
        self.cfg = cfg
        self.cl_method = str(getattr(cfg, "cl_method", "single")).strip().lower()
        self.train_adapter = bool(getattr(cfg, "train_adapter", True))
        self.adapter_strategy = str(getattr(cfg, "adapter_strategy", "multi")).lower()
        if self.adapter_strategy not in {"single", "multi"}:
            raise ValueError(f"Invalid adapter_strategy={self.adapter_strategy}")
        self.use_gate = False
        self.freeze_prev_adapters = bool(getattr(cfg, "freeze_prev_adapters", True))
        self.accumulate_all_adapters = self.adapter_strategy == "multi" and self.cl_method in {
            "cl_multi",
            "cl_multi_o",
            "cl_multi_sd",
        }
        self.use_adapter_scalars = self.cl_method == "cl_multi_sd"
        self.use_orthogonal_constraint = self.cl_method == "cl_multi_o"
        self.hidden_size = int(getattr(cfg, "hidden_size", 0))
        if self.hidden_size <= 0:
            raise ValueError("cfg.hidden_size must be initialized before applying continual LoRA.")

        if self.adapter_strategy == "single":
            self.adapter_names = [self._adapter_name(0)]
            self.current_adapter = self._adapter_name(0)
        else:
            self.adapter_names = [self._adapter_name(task_idx) for task_idx in range(cfg.cl_task_idx + 1)]
            self.current_adapter = self._adapter_name(cfg.cl_task_idx)
        if not self.train_adapter:
            self.trainable_adapters = set()
        elif self.freeze_prev_adapters:
            self.trainable_adapters = {self.current_adapter}
        else:
            self.trainable_adapters = set(self.adapter_names)
        if self.use_adapter_scalars and self.train_adapter:
            self.trainable_scalar_adapters = set(self.adapter_names)
        else:
            self.trainable_scalar_adapters = set()

        self.lora_layers: Dict[str, nn.Module] = {}
        self._route_mode = "task"
        self._route_task_idx = int(getattr(cfg, "cl_task_idx", 0))
        self._visual_hook_handle = None
        self._cached_visual_feature: Optional[torch.Tensor] = None
        self._cached_visual_split_sizes: Optional[List[int]] = None
        self._cached_visual_args = None
        self._cached_visual_kwargs = None

        for param in self.base_model.parameters():
            param.requires_grad = False

        print("train_adapter:",self.train_adapter, self.adapter_strategy, self.adapter_names)
        self._register_visual_feature_hook()
        self._inject_lora_layers()

    @staticmethod
    def _adapter_name(task_idx: int) -> str:
        return f"task_{task_idx}"

    def _inject_lora_layers(self) -> None:
        replaced_count = 0

        for module_name, module in list(self.base_model.named_modules()):
            if not _is_target_linear_module(module_name, module, self.cfg.target_modules):
                continue

            wrapped_module = MultiAdapterLoRALinear(
                base_layer=module,
                adapter_names=self.adapter_names,
                current_adapter=self.current_adapter,
                r=self.cfg.lora_r,
                lora_scaling=float(getattr(self.cfg, "lora_scaling", 2.0)),
                train_adapter=self.train_adapter,
                trainable_adapters=self.trainable_adapters,
                accumulate_all=self.accumulate_all_adapters,
                use_adapter_scalars=self.use_adapter_scalars,
                trainable_scalar_adapters=self.trainable_scalar_adapters,
                alpha_init=float(getattr(self.cfg, "sd_alpha_init", 1.0)),
                active_adapters_provider=self._get_active_adapters_for_forward,
                adapters_enabled_provider=self._adapters_enabled_for_forward,
            )

            _set_module_by_name(self.base_model, module_name, wrapped_module)
            self.lora_layers[module_name] = wrapped_module
            replaced_count += 1

        if replaced_count == 0:
            raise ValueError(f"No target Linear modules matched pattern: {self.cfg.target_modules}")

        print(
            f"Injected continual LoRA into {replaced_count} modules; "
            f"current adapter={self.current_adapter}, total adapters={len(self.adapter_names)}, "
            f"train_adapter={self.train_adapter}, strategy={self.adapter_strategy}, "
            f"freeze_prev={self.freeze_prev_adapters}, accumulate_all={self.accumulate_all_adapters}, "
            f"use_adapter_scalars={self.use_adapter_scalars}"
        )

    def _resolve_visual_module(self) -> Optional[nn.Module]:
        candidates = []
        visual = getattr(self.base_model, "visual", None)
        if isinstance(visual, nn.Module):
            candidates.append(visual)
        model_obj = getattr(self.base_model, "model", None)
        model_visual = getattr(model_obj, "visual", None) if model_obj is not None else None
        if isinstance(model_visual, nn.Module):
            candidates.append(model_visual)
        for module in candidates:
            return module
        return None

    def _extract_visual_split_sizes(self, grid_thw: Optional[torch.Tensor]) -> Optional[List[int]]:
        if grid_thw is None or not isinstance(grid_thw, torch.Tensor):
            return None
        if grid_thw.dim() != 2 or grid_thw.shape[-1] != 3:
            return None
        visual_module = self._resolve_visual_module()
        spatial_merge_size = getattr(visual_module, "spatial_merge_size", None)
        if spatial_merge_size is None:
            return None
        split_sizes = (grid_thw.prod(-1) // int(spatial_merge_size) ** 2).tolist()
        if any(int(split_size) <= 0 for split_size in split_sizes):
            return None
        return [int(split_size) for split_size in split_sizes]

    def _extract_visual_feature_from_output(self, output, grid_thw: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if output is None:
            return None
        if isinstance(output, tuple):
            hidden_states = output[0]
        elif isinstance(output, dict):
            hidden_states = output.get("last_hidden_state", None)
        else:
            hidden_states = output
        if hidden_states is None or grid_thw is None:
            return None
        if not isinstance(hidden_states, torch.Tensor) or not isinstance(grid_thw, torch.Tensor):
            return None
        if hidden_states.dim() != 2 or grid_thw.dim() != 2 or grid_thw.shape[-1] != 3:
            return None
        split_sizes = self._extract_visual_split_sizes(grid_thw)
        if split_sizes is None:
            return None
        self._cached_visual_split_sizes = split_sizes
        if sum(split_sizes) != hidden_states.shape[0]:
            return None
        pooled_features = []
        start = 0
        for split_size in split_sizes:
            end = start + int(split_size)
            if end <= start:
                return None
            pooled_features.append(hidden_states[start:end].mean(dim=0))
            start = end
        if not pooled_features:
            return None
        return torch.stack(pooled_features, dim=0)

    def _register_visual_feature_hook(self) -> None:
        visual_module = self._resolve_visual_module()
        if visual_module is None:
            print("Warning: failed to locate visual module for continual-LoRA feature hook; KG visual features unavailable.")
            return

        def _pre_hook(_module, args, kwargs):
            self._cached_visual_args = tuple(args)
            self._cached_visual_kwargs = dict(kwargs)
            grid_thw = kwargs.get("grid_thw", None)
            if grid_thw is None and len(args) >= 2:
                grid_thw = args[1]
            self._cached_visual_split_sizes = self._extract_visual_split_sizes(grid_thw)

        def _hook(_module, args, kwargs, output):
            grid_thw = kwargs.get("grid_thw", None)
            if grid_thw is None and len(args) >= 2:
                grid_thw = args[1]
            pooled_feature = self._extract_visual_feature_from_output(output, grid_thw)
            if pooled_feature is not None:
                self._cached_visual_feature = pooled_feature.to(dtype=torch.float32)

        visual_module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        self._visual_hook_handle = visual_module.register_forward_hook(_hook, with_kwargs=True)

    def _adapters_enabled_for_forward(self) -> bool:
        return self._route_mode != "no_lora"

    def _get_active_adapters_for_forward(self) -> List[str]:
        if self._route_mode == "no_lora":
            return []
        if self.adapter_strategy == "single" or len(self.adapter_names) <= 1:
            return [self.adapter_names[0]] if self.adapter_names else []
        if self._route_mode == "task":
            adapter_name = self._adapter_name(int(self._route_task_idx))
            if self.accumulate_all_adapters:
                valid_adapters = [
                    name
                    for name in self.adapter_names
                    if int(name.split("_")[-1]) <= int(self._route_task_idx)
                ]
                return valid_adapters if valid_adapters else ([adapter_name] if adapter_name in self.adapter_names else [])
            return [adapter_name] if adapter_name in self.adapter_names else []
        if self.accumulate_all_adapters:
            return list(self.adapter_names)
        return [self.current_adapter]

    def set_route_no_lora(self) -> None:
        self._route_mode = "no_lora"

    def set_route_task(self, task_idx: int) -> None:
        self._route_mode = "task"
        self._route_task_idx = int(task_idx)

    def print_trainable_parameters(self) -> None:
        trainable_count = 0
        total_count = 0

        for _, param in self.named_parameters():
            total_count += param.numel()
            if param.requires_grad:
                trainable_count += param.numel()

        ratio = 100.0 * trainable_count / total_count if total_count else 0.0
        print(f"trainable params: {trainable_count} || all params: {total_count} || trainable%: {ratio:.6f}")

    def export_continual_lora_state(self) -> Dict[str, object]:
        lora_states = {}
        for module_name, layer in self.lora_layers.items():
            if isinstance(layer, MultiAdapterLoRALinear):
                lora_states[module_name] = layer.export_adapter_state()

        return {"lora_layers": lora_states}

    def load_continual_lora_state(self, state: Dict[str, object]) -> None:

        for module_name, layer_state in state["lora_layers"].items():
            layer = self.lora_layers[module_name]
            for adapter_name, adapter_state in layer_state.items():
                layer.load_adapter_state(adapter_name, adapter_state)

    def compute_orthogonal_loss(self) -> torch.Tensor:
        ref_param = next(self.parameters())
        zero = torch.zeros((), device=ref_param.device, dtype=torch.float32)
        if not self.use_orthogonal_constraint:
            return zero
        if self.current_adapter not in self.adapter_names:
            return zero

        current_idx = self.adapter_names.index(self.current_adapter)
        if current_idx <= 0:
            return zero

        total_loss = None
        term_count = 0
        for layer in self.lora_layers.values():
            if not isinstance(layer, MultiAdapterLoRALinear):
                continue
            current_a = layer.lora_A[self.current_adapter].to(dtype=torch.float32)
            for prev_adapter_name in self.adapter_names[:current_idx]:
                prev_a = layer.lora_A[prev_adapter_name].to(dtype=torch.float32)
                orth_term = torch.mean((prev_a @ current_a.transpose(0, 1)).pow(2))
                total_loss = orth_term if total_loss is None else total_loss + orth_term
                term_count += 1

        if total_loss is None or term_count <= 0:
            return zero
        return total_loss / float(term_count)

    def forward(self, *args, **kwargs):
        self._cached_visual_feature = None
        self._cached_visual_split_sizes = None
        self._cached_visual_args = None
        self._cached_visual_kwargs = None
        kwargs = dict(kwargs)
        kwargs["output_hidden_states"] = True
        kwargs["labels"] = None

        return self.base_model(*args, **kwargs)

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self, **kwargs) -> None:
        if hasattr(self.base_model, "gradient_checkpointing_disable"):
            self.base_model.gradient_checkpointing_disable(**kwargs)

    @property
    def visual(self):
        return getattr(self.base_model, "visual", None)

    @property
    def model(self):
        return getattr(self.base_model, "model", None)


class SharedSpecificLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        specific_adapter_names: List[str],
        shared_r: int,
        specific_r: int,
        lora_scaling: float,
        shared_trainable: bool,
        specific_trainable: Optional[Set[str]],
        specific_weight_provider,
        shared_enabled_provider=None,
    ):
        super().__init__()
        if shared_r <= 0:
            raise ValueError(f"Shared LoRA rank must be positive, got {shared_r}")
        if specific_r <= 0:
            raise ValueError(f"Specific LoRA rank must be positive, got {specific_r}")

        self.base_layer = base_layer
        self.specific_adapter_names = list(specific_adapter_names)
        self.shared_r = int(shared_r)
        self.specific_r = int(specific_r)
        self.lora_scaling = float(lora_scaling)
        self.shared_scaling = self.lora_scaling
        self.specific_scaling = self.lora_scaling
        self.specific_weight_provider = specific_weight_provider
        self.shared_enabled_provider = shared_enabled_provider

        weight = self.base_layer.weight
        self.shared_lora_A = nn.Parameter(torch.empty(self.shared_r, self.base_layer.in_features, dtype=weight.dtype, device=weight.device))
        self.shared_lora_B = nn.Parameter(torch.zeros(self.base_layer.out_features, self.shared_r, dtype=weight.dtype, device=weight.device))
        nn.init.kaiming_uniform_(self.shared_lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.shared_lora_B)
        self.shared_lora_A.requires_grad = bool(shared_trainable)
        self.shared_lora_B.requires_grad = bool(shared_trainable)

        self.specific_lora_A = nn.ParameterDict()
        self.specific_lora_B = nn.ParameterDict()
        specific_trainable = set(specific_trainable or set())
        for adapter_name in self.specific_adapter_names:
            a_param = nn.Parameter(torch.empty(self.specific_r, self.base_layer.in_features, dtype=weight.dtype, device=weight.device))
            b_param = nn.Parameter(torch.zeros(self.base_layer.out_features, self.specific_r, dtype=weight.dtype, device=weight.device))
            nn.init.kaiming_uniform_(a_param, a=math.sqrt(5))
            nn.init.zeros_(b_param)
            is_trainable = adapter_name in specific_trainable
            a_param.requires_grad = is_trainable
            b_param.requires_grad = is_trainable
            self.specific_lora_A[adapter_name] = a_param
            self.specific_lora_B[adapter_name] = b_param

    def set_shared_trainable(self, trainable: bool) -> None:
        self.shared_lora_A.requires_grad = bool(trainable)
        self.shared_lora_B.requires_grad = bool(trainable)

    def set_specific_trainable(self, adapter_name: str, trainable: bool) -> None:
        if adapter_name not in self.specific_lora_A:
            return
        self.specific_lora_A[adapter_name].requires_grad = bool(trainable)
        self.specific_lora_B[adapter_name].requires_grad = bool(trainable)

    def set_all_specific_trainable(self, trainable: bool) -> None:
        for adapter_name in self.specific_adapter_names:
            self.set_specific_trainable(adapter_name, trainable)

    def export_state(self) -> Dict[str, object]:
        specific_state = {}
        for adapter_name in self.specific_adapter_names:
            specific_state[adapter_name] = {
                "lora_A": self.specific_lora_A[adapter_name].detach().cpu(),
                "lora_B": self.specific_lora_B[adapter_name].detach().cpu(),
            }
        return {
            "shared": {
                "lora_A": self.shared_lora_A.detach().cpu(),
                "lora_B": self.shared_lora_B.detach().cpu(),
            },
            "specific": specific_state,
        }

    def load_state(self, state: Dict[str, object]) -> None:
        shared_state = state["shared"]
        self.shared_lora_A.data.copy_(shared_state["lora_A"].to(device=self.shared_lora_A.device, dtype=self.shared_lora_A.dtype))
        self.shared_lora_B.data.copy_(shared_state["lora_B"].to(device=self.shared_lora_B.device, dtype=self.shared_lora_B.dtype))

        specific_state = state["specific"]
        for adapter_name, adapter_state in specific_state.items():
            self.specific_lora_A[adapter_name].data.copy_(
                adapter_state["lora_A"].to(device=self.specific_lora_A[adapter_name].device, dtype=self.specific_lora_A[adapter_name].dtype)
            )
            self.specific_lora_B[adapter_name].data.copy_(
                adapter_state["lora_B"].to(device=self.specific_lora_B[adapter_name].device, dtype=self.specific_lora_B[adapter_name].dtype)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)

        shared_enabled = True if self.shared_enabled_provider is None else bool(self.shared_enabled_provider())
        if shared_enabled:
            shared_hidden = F.linear(x, self.shared_lora_A)
            shared_delta = F.linear(shared_hidden, self.shared_lora_B)
            result = result + shared_delta * self.shared_scaling

        if not self.specific_adapter_names:
            return result

        specific_weights = self.specific_weight_provider(x=x, device=x.device)
        if specific_weights is None or specific_weights.numel() == 0:
            return result

        for idx, adapter_name in enumerate(self.specific_adapter_names):
            gate = specific_weights[:, idx].to(device=x.device, dtype=x.dtype)
            while gate.dim() < x.dim():
                gate = gate.unsqueeze(-1)
            specific_hidden = F.linear(x, self.specific_lora_A[adapter_name])
            specific_delta = F.linear(specific_hidden, self.specific_lora_B[adapter_name])
            result = result + specific_delta * gate * self.specific_scaling

        return result


class SharedSpecificContinualLoRABackbone(nn.Module):
    def __init__(self, base_model: nn.Module, cfg):
        super().__init__()
        if not cfg.target_modules:
            raise ValueError("`target_modules` must be provided when LoRA is enabled.")

        self.base_model = base_model
        self.cfg = cfg
        self.hidden_size = int(getattr(cfg, "hidden_size", 0))
        if self.hidden_size <= 0:
            raise ValueError("cfg.hidden_size must be initialized before applying shared-specific LoRA.")

        self.current_task_idx = int(getattr(cfg, "cl_task_idx", 0))
        self.use_gate = True
        self.adapter_names = [self._adapter_name(task_idx) for task_idx in range(0, self.current_task_idx + 1)]
        self.specific_adapter_names = [self._adapter_name(task_idx) for task_idx in range(0, self.current_task_idx + 1)]
        self.current_specific_adapter = self._adapter_name(self.current_task_idx)
        self.train_adapter = bool(getattr(cfg, "train_adapter", True))
        self.gate_feature_source = _normalize_gate_feature_source(
            getattr(cfg, "gate_feature_source", "no_lora")
        )
        self.gate_source_names = ["no_lora", "shared_only", QWEN3_VL_EMBEDDING_2B_SOURCE, SCNN_GATE_SOURCE]
        self.active_gate_source = self.gate_source_names[0]

        self.lora_layers: Dict[str, SharedSpecificLoRALinear] = {}
        self.global_gate_mlps = nn.ModuleDict()
        self.gate_feature_dims: Dict[str, int] = {
            "no_lora": self.hidden_size,
            "shared_only": self.hidden_size,
            QWEN3_VL_EMBEDDING_2B_SOURCE: QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM,
            SCNN_GATE_SOURCE: SCNN_EMBEDDING_DIM,
        }
        self.gate_image_encoders = nn.ModuleDict()
        self._gate_image_batch: Optional[List[object]] = None
        self._visual_hook_handle = None
        self._cached_visual_feature: Optional[torch.Tensor] = None
        self._cached_gate_embedding_feature: Optional[torch.Tensor] = None
        self._cached_visual_split_sizes: Optional[List[int]] = None
        self._cached_gate_logits: Optional[torch.Tensor] = None
        self._cached_gate_values: Optional[torch.Tensor] = None
        self._cached_specific_weights: Dict[int, torch.Tensor] = {}
        self._last_gate_logits: Optional[torch.Tensor] = None
        self._last_gate_values: Optional[torch.Tensor] = None
        self._route_mode = "shared_only"
        self._route_task_idx = 0
        self._route_class_weights: Optional[torch.Tensor] = None
        self._skip_gate_output_compute = False
        self._cached_visual_args = None
        self._cached_visual_kwargs = None

        for param in self.base_model.parameters():
            param.requires_grad = False

        self._build_global_gate()
        self._register_visual_feature_hook()
        self._inject_lora_layers()

    @staticmethod
    def _adapter_name(task_idx: int) -> str:
        return f"task_{task_idx}"

    def _inject_lora_layers(self) -> None:
        replaced_count = 0
        specific_trainable = {self.current_specific_adapter} if self.current_specific_adapter is not None and self.train_adapter else set()
        shared_lora_r = int(getattr(self.cfg, "shared_lora_r", None) or self.cfg.lora_r)
        task_lora_r = int(getattr(self.cfg, "task_lora_r", None) or self.cfg.lora_r)

        for module_name, module in list(self.base_model.named_modules()):
            if not _is_target_linear_module(module_name, module, self.cfg.target_modules):
                continue

            wrapped_module = SharedSpecificLoRALinear(
                base_layer=module,
                specific_adapter_names=self.specific_adapter_names,
                shared_r=shared_lora_r,
                specific_r=task_lora_r,
                lora_scaling=float(getattr(self.cfg, "lora_scaling", 2.0)),
                shared_trainable=self.train_adapter,
                specific_trainable=specific_trainable,
                specific_weight_provider=self._get_specific_weights,
                shared_enabled_provider=self._shared_lora_enabled,
            )
            _set_module_by_name(self.base_model, module_name, wrapped_module)
            self.lora_layers[module_name] = wrapped_module
            replaced_count += 1

        if replaced_count == 0:
            raise ValueError(f"No target Linear modules matched pattern: {self.cfg.target_modules}")

        print(
            f"Injected shared-specific continual LoRA into {replaced_count} modules; "
            f"current_task={self.current_task_idx}, specific_adapters={self.specific_adapter_names}, "
            f"shared_lora_r={shared_lora_r}, task_lora_r={task_lora_r}"
        )

    def _resolve_visual_module(self) -> Optional[nn.Module]:
        candidates = []
        visual = getattr(self.base_model, "visual", None)
        if isinstance(visual, nn.Module):
            candidates.append(visual)
        model_obj = getattr(self.base_model, "model", None)
        model_visual = getattr(model_obj, "visual", None) if model_obj is not None else None
        if isinstance(model_visual, nn.Module):
            candidates.append(model_visual)
        for module in candidates:
            return module
        return None

    def _is_image_encoder_source(self, source_name: str) -> bool:
        normalized = str(source_name).strip().lower()
        return normalized in {QWEN3_VL_EMBEDDING_2B_SOURCE, SCNN_GATE_SOURCE}

    def _ensure_gate_image_encoder(self, source_name: str) -> None:
        normalized = str(source_name).strip().lower()
        if not self._is_image_encoder_source(normalized):
            return
        if normalized in self.gate_image_encoders:
            return
        if normalized == QWEN3_VL_EMBEDDING_2B_SOURCE:
            encoder = Qwen3VLEmbeddingImageEncoder()
        elif normalized == SCNN_GATE_SOURCE:
            encoder = SCNNImageEncoder()
        else:
            raise ValueError(f"Unsupported image gate source `{normalized}`")
        self.gate_image_encoders[normalized] = encoder
        self.gate_feature_dims[normalized] = int(encoder.embedding_dim)

    def _extract_gate_feature_from_visual_output(self, output, grid_thw: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if output is None:
            return None
        if isinstance(output, tuple):
            hidden_states = output[0]
        elif isinstance(output, dict):
            hidden_states = output.get("last_hidden_state", None)
        else:
            hidden_states = output

        if hidden_states is None or grid_thw is None:
            return None
        if not isinstance(hidden_states, torch.Tensor) or not isinstance(grid_thw, torch.Tensor):
            return None
        if hidden_states.dim() != 2 or grid_thw.dim() != 2 or grid_thw.shape[-1] != 3:
            return None

        split_sizes = self._extract_visual_split_sizes(grid_thw)
        if split_sizes is None:
            return None
        self._cached_visual_split_sizes = split_sizes
        if sum(split_sizes) != hidden_states.shape[0]:
            return None

        pooled_features = []
        start = 0
        for split_size in split_sizes:
            end = start + int(split_size)
            if end <= start:
                return None
            pooled_features.append(hidden_states[start:end].mean(dim=0))
            start = end

        if not pooled_features:
            return None
        return torch.stack(pooled_features, dim=0)

    def _extract_visual_split_sizes(self, grid_thw: Optional[torch.Tensor]) -> Optional[List[int]]:
        if grid_thw is None or not isinstance(grid_thw, torch.Tensor):
            return None
        if grid_thw.dim() != 2 or grid_thw.shape[-1] != 3:
            return None
        visual_module = self._resolve_visual_module()
        spatial_merge_size = getattr(visual_module, "spatial_merge_size", None)
        if spatial_merge_size is None:
            return None

        split_sizes = (grid_thw.prod(-1) // int(spatial_merge_size) ** 2).tolist()
        if any(int(split_size) <= 0 for split_size in split_sizes):
            return None
        return [int(split_size) for split_size in split_sizes]

    def _register_visual_feature_hook(self) -> None:
        visual_module = self._resolve_visual_module()
        if visual_module is None:
            print("Warning: failed to locate visual module for shared-specific gate hook; visual gate will not be available.")
            return

        def _pre_hook(_module, args, kwargs):
            self._cached_visual_args = tuple(args)
            self._cached_visual_kwargs = dict(kwargs)
            grid_thw = kwargs.get("grid_thw", None)
            if grid_thw is None and len(args) >= 2:
                grid_thw = args[1]
            self._cached_visual_split_sizes = self._extract_visual_split_sizes(grid_thw)

        def _hook(_module, args, kwargs, output):
            grid_thw = kwargs.get("grid_thw", None)
            if grid_thw is None and len(args) >= 2:
                grid_thw = args[1]
            pooled_feature = self._extract_gate_feature_from_visual_output(output, grid_thw)
            if pooled_feature is not None:
                self._cached_visual_feature = pooled_feature.to(dtype=torch.float32)

        visual_module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        self._visual_hook_handle = visual_module.register_forward_hook(_hook, with_kwargs=True)

    def _shared_lora_enabled(self) -> bool:
        return self._route_mode not in {"no_lora", "task_only", "external_task_only"}

    def _build_global_gate(self) -> None:
        self.global_gate_mlps = nn.ModuleDict()
        for source_name in self.gate_source_names:
            input_dim = int(self.gate_feature_dims[source_name])
            gate_hidden = _gate_hidden_dim(input_dim)
            gate_mlp = nn.Sequential(
                nn.Linear(input_dim, gate_hidden, bias=False, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(gate_hidden, self.current_task_idx + 1, bias=False, dtype=torch.float32),
            )
            for param in gate_mlp.parameters():
                param.requires_grad = False
            self.global_gate_mlps[source_name] = gate_mlp

    def _load_single_gate_state(self, gate_mlp: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
        gate_mlp.load_state_dict(state_dict)

    def _load_global_gate_state(self, state: Optional[Dict[str, object]]) -> None:
        if state is None or not self.global_gate_mlps:
            return
        for source_name, source_state in state["gate_sources"].items():
            self._load_single_gate_state(self.global_gate_mlps[str(source_name)], source_state["state_dict"])

    def _compute_gate_outputs(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        gate_mlp = self.global_gate_mlps[self.active_gate_source] if self.active_gate_source in self.global_gate_mlps else None
        if gate_mlp is None:
            return None, None
        if self.active_gate_source in self.gate_image_encoders:
            if self._cached_gate_embedding_feature is None:
                if not self._gate_image_batch:
                    return None, None
                encoder_device = next(gate_mlp.parameters()).device
                gate_image_encoder = self.gate_image_encoders[self.active_gate_source]
                self._cached_gate_embedding_feature = gate_image_encoder.encode_images(
                    self._gate_image_batch,
                    device=encoder_device,
                )
            source_feature = self._cached_gate_embedding_feature
        else:
            if self._cached_visual_feature is None:
                return None, None
            source_feature = self._cached_visual_feature
        if self._cached_gate_logits is not None and self._cached_gate_values is not None:
            return self._cached_gate_logits, self._cached_gate_values
        gate_logits = gate_mlp(source_feature.to(dtype=torch.float32))
        gate_values = torch.softmax(gate_logits, dim=-1)
        self._cached_gate_logits = gate_logits
        self._cached_gate_values = gate_values
        return gate_logits, gate_values

    def _build_task_specific_weights(self, batch_size: int, device: torch.device, task_idx: int) -> torch.Tensor:
        if not self.specific_adapter_names:
            return torch.zeros(batch_size, 0, device=device, dtype=torch.float32)
        specific_weights = torch.zeros(batch_size, len(self.specific_adapter_names), device=device, dtype=torch.float32)
        adapter_name = self._adapter_name(task_idx)
        if adapter_name not in self.specific_adapter_names:
            return specific_weights
        specific_idx = self.specific_adapter_names.index(adapter_name)
        specific_weights[:, specific_idx] = 1.0
        return specific_weights

    def _build_external_specific_weights(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if not self.specific_adapter_names:
            return torch.zeros(batch_size, 0, device=device, dtype=torch.float32)
        if self._route_class_weights is None:
            raise RuntimeError("External class weights were not set before route=external forward.")
        class_weights = self._route_class_weights.to(device=device, dtype=torch.float32)
        expected_classes = self.current_task_idx + 1
        if class_weights.dim() != 2 or class_weights.shape[0] != batch_size or class_weights.shape[1] != expected_classes:
            raise ValueError(
                f"Invalid external class weights shape={tuple(class_weights.shape)}; "
                f"expected ({batch_size}, {expected_classes})"
            )
        if class_weights.shape[1] != len(self.specific_adapter_names):
            raise ValueError(
                f"Specific class weight count mismatch: class_weights.shape[1]={class_weights.shape[1]}, "
                f"specific_adapters={len(self.specific_adapter_names)}"
            )
        return class_weights

    def _infer_sample_batch_size(self, x: torch.Tensor) -> int:
        if x.dim() != 2:
            return int(x.shape[0])
        if self._route_class_weights is not None:
            return int(self._route_class_weights.shape[0])
        if self._cached_gate_logits is not None:
            return int(self._cached_gate_logits.shape[0])
        if self._cached_gate_values is not None:
            return int(self._cached_gate_values.shape[0])
        if self._cached_visual_feature is not None:
            return int(self._cached_visual_feature.shape[0])
        return int(x.shape[0])

    def _align_specific_weights_to_input(self, sample_weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if sample_weights.shape[0] == int(x.shape[0]):
            return sample_weights.to(device=x.device, dtype=torch.float32)

        if x.dim() == 2 and self._cached_visual_split_sizes is not None:
            split_sizes = [int(v) for v in self._cached_visual_split_sizes]
            if len(split_sizes) == int(sample_weights.shape[0]):
                total_tokens = int(x.shape[0])
                split_sum = int(sum(split_sizes))
                if split_sum > 0 and total_tokens % split_sum == 0:
                    scale = total_tokens // split_sum
                    scaled_splits = [int(v) * int(scale) for v in split_sizes]
                    repeats = torch.tensor(scaled_splits, device=sample_weights.device, dtype=torch.long)
                    return torch.repeat_interleave(sample_weights, repeats=repeats, dim=0).to(
                        device=x.device, dtype=torch.float32
                    )

        if x.dim() == 2 and sample_weights.shape[0] > 0 and int(x.shape[0]) % int(sample_weights.shape[0]) == 0:
            repeat_factor = int(x.shape[0]) // int(sample_weights.shape[0])
            return torch.repeat_interleave(sample_weights, repeats=repeat_factor, dim=0).to(device=x.device, dtype=torch.float32)

        raise ValueError(
            f"Failed to align specific weights shape={tuple(sample_weights.shape)} "
            f"to input shape={tuple(x.shape)}"
        )

    def _get_specific_weights(self, x: torch.Tensor, device: torch.device) -> Optional[torch.Tensor]:
        batch_size = self._infer_sample_batch_size(x)
        cached = self._cached_specific_weights.get(batch_size)
        if cached is not None:
            return self._align_specific_weights_to_input(cached, x)

        if self._route_mode in {"shared_only", "no_lora"}:
            return None
        if self._route_mode in {"task", "task_only"}:
            weights = self._build_task_specific_weights(batch_size=batch_size, device=device, task_idx=int(self._route_task_idx))
        elif self._route_mode in {"external", "external_task_only"}:
            weights = self._build_external_specific_weights(batch_size=batch_size, device=device)
        else:
            raise ValueError(f"Unsupported shared-specific route mode={self._route_mode}")

        self._cached_specific_weights[batch_size] = weights
        return self._align_specific_weights_to_input(weights, x)

    def set_route_shared_only(self) -> None:
        self._route_mode = "shared_only"
        self._route_task_idx = 0
        self._route_class_weights = None

    def set_route_no_lora(self) -> None:
        self._route_mode = "no_lora"
        self._route_task_idx = 0
        self._route_class_weights = None

    def set_route_task(self, task_idx: int) -> None:
        self._route_mode = "task"
        self._route_task_idx = int(task_idx)
        self._route_class_weights = None

    def set_route_task_only(self, task_idx: int) -> None:
        self._route_mode = "task_only"
        self._route_task_idx = int(task_idx)
        self._route_class_weights = None

    def set_route_external_class_weights(self, class_weights: torch.Tensor) -> None:
        if not torch.is_tensor(class_weights):
            raise TypeError("class_weights must be a torch.Tensor")
        self._route_mode = "external"
        self._route_task_idx = 0
        self._route_class_weights = class_weights.detach()

    def set_route_external_task_only_class_weights(self, class_weights: torch.Tensor) -> None:
        if not torch.is_tensor(class_weights):
            raise TypeError("class_weights must be a torch.Tensor")
        self._route_mode = "external_task_only"
        self._route_task_idx = 0
        self._route_class_weights = class_weights.detach()

    def set_active_gate_source(self, source_name: str) -> None:
        normalized = _normalize_gate_eval_source(source_name)
        if normalized not in self.gate_source_names:
            raise ValueError(
                f"Unsupported gate source `{normalized}`. Available sources: {self.gate_source_names}"
            )
        self._ensure_gate_image_encoder(normalized)
        self.active_gate_source = normalized

    def get_gate_source_names(self) -> List[str]:
        return list(self.gate_source_names)

    def compute_image_gate_outputs(self, raw_batch: Optional[List[dict]], source_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        normalized = _normalize_gate_eval_source(source_name)
        if not self._is_image_encoder_source(normalized):
            raise ValueError(f"compute_image_gate_outputs only supports image gate sources, got `{normalized}`")
        self.set_active_gate_source(normalized)
        self.set_gate_image_batch(raw_batch)
        self._cached_gate_embedding_feature = None
        self._cached_gate_logits = None
        self._cached_gate_values = None
        gate_logits, gate_values = self._compute_gate_outputs()
        if gate_logits is None or gate_values is None:
            raise RuntimeError(f"Failed to compute image gate outputs for source `{normalized}`")
        return gate_logits, gate_values

    def set_gate_image_batch(self, raw_batch: Optional[List[dict]]) -> None:
        if not raw_batch:
            self._gate_image_batch = None
            return
        self._gate_image_batch = [item["image"] for item in raw_batch if isinstance(item, dict) and item.get("image") is not None]

    def set_gate_output_enabled(self, enabled: bool) -> None:
        self._skip_gate_output_compute = not bool(enabled)

    def get_last_gate_values(self) -> Optional[torch.Tensor]:
        return self._last_gate_values

    def get_last_gate_logits(self) -> Optional[torch.Tensor]:
        return self._last_gate_logits

    def get_last_visual_feature(self) -> Optional[torch.Tensor]:
        return self._cached_visual_feature

    def set_shared_trainable(self, trainable: bool) -> int:
        affected = 0
        for layer in self.lora_layers.values():
            layer.set_shared_trainable(trainable)
            affected += 1
        print(f"Shared LoRA set to {'trainable' if trainable else 'frozen'} across {affected} layers")
        return affected

    def set_all_specific_trainable(self, trainable: bool) -> int:
        affected = 0
        for layer in self.lora_layers.values():
            layer.set_all_specific_trainable(trainable)
            affected += len(layer.specific_adapter_names)
        print(f"Specific LoRA set to {'trainable' if trainable else 'frozen'} across {affected} adapters")
        return affected

    def set_current_specific_trainable(self, trainable: bool) -> int:
        if self.current_specific_adapter is None:
            return 0
        affected = 0
        for layer in self.lora_layers.values():
            layer.set_specific_trainable(self.current_specific_adapter, trainable)
            affected += 1
        print(
            f"Current specific `{self.current_specific_adapter}` set to "
            f"{'trainable' if trainable else 'frozen'} across {affected} layers"
        )
        return affected

    def set_gate_trainable(self, trainable: bool) -> int:
        if not self.global_gate_mlps:
            return 0
        count = 0
        for gate_mlp in self.global_gate_mlps.values():
            for param in gate_mlp.parameters():
                param.requires_grad = bool(trainable)
                count += 1
        print(f"Gate classifier set to {'trainable' if trainable else 'frozen'} across {count} tensors")
        return count

    def print_trainable_parameters(self) -> None:
        trainable_count = 0
        total_count = 0
        for _, param in self.named_parameters():
            total_count += param.numel()
            if param.requires_grad:
                trainable_count += param.numel()
        ratio = 100.0 * trainable_count / total_count if total_count else 0.0
        print(f"trainable params: {trainable_count} || all params: {total_count} || trainable%: {ratio:.6f}")

    def export_continual_lora_state(self) -> Dict[str, object]:
        lora_states = {}
        for module_name, layer in self.lora_layers.items():
            lora_states[module_name] = layer.export_state()
        return {"lora_layers": lora_states}

    def export_gate_state(self, source_name: Optional[str] = None) -> Dict[str, object]:
        export_source = self.active_gate_source if source_name is None else str(source_name).strip().lower()
        if export_source not in self.gate_source_names:
            raise ValueError(f"Unsupported gate source `{export_source}` for export.")
        return {
            "gate_sources": {
                export_source: {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in self.global_gate_mlps[export_source].state_dict().items()
                    },
                }
            }
        }

    def load_continual_lora_state(self, state: Dict[str, object]) -> None:

        for module_name, layer_state in state["lora_layers"].items():
            self.lora_layers[module_name].load_state(layer_state)

    def load_gate_state(self, state: Dict[str, object], source_name: Optional[str] = None) -> None:
        if source_name is not None:
            self.set_active_gate_source(source_name)
        self._load_global_gate_state(state)

    def forward(self, *args, **kwargs):
        self._cached_visual_feature = None
        self._cached_visual_split_sizes = None
        self._cached_gate_embedding_feature = None
        self._cached_gate_logits = None
        self._cached_gate_values = None
        self._cached_specific_weights = {}
        self._last_gate_logits = None
        self._last_gate_values = None
        self._cached_visual_args = None
        self._cached_visual_kwargs = None

        kwargs = dict(kwargs)
        kwargs["output_hidden_states"] = True
        kwargs["labels"] = None
        outputs = self.base_model(*args, **kwargs)

        if not self._skip_gate_output_compute:
            gate_logits, gate_values = self._compute_gate_outputs()
            if gate_logits is not None:
                self._last_gate_logits = gate_logits
            if gate_values is not None:
                self._last_gate_values = gate_values
        return outputs

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self, **kwargs) -> None:
        if hasattr(self.base_model, "gradient_checkpointing_disable"):
            self.base_model.gradient_checkpointing_disable(**kwargs)

    @property
    def visual(self):
        return getattr(self.base_model, "visual", None)

    @property
    def model(self):
        return getattr(self.base_model, "model", None)
