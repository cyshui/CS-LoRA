import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from src.config import RIQAConfig
from src.loss import PLCCFidelityLoss


class L2Norm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features, p=2, dim=-1, eps=self.eps)


class RIQA(nn.Module):
    def __init__(self, config: RIQAConfig, backbone):
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.cl_method = str(getattr(self.config, "cl_method", "single")).strip().lower()
        self.current_task_idx = int(getattr(self.config, "cl_task_idx", 0))
        self.use_task_regression_heads = self.cl_method in {
            "cl_singlemr_kg",
            "cl_singlemr_lwf_kg",
            "cl_mutimr_kg",
        }
        if self.use_task_regression_heads:
            self.task_regression_heads = nn.ModuleDict(
                {
                    self._head_name(task_idx): self._build_regression_head()
                    for task_idx in range(self.current_task_idx + 1)
                }
            )
            self._shared_regression_head = None
        else:
            self.task_regression_heads = nn.ModuleDict()
            self._shared_regression_head = self._build_regression_head()
        self.loss_fct = PLCCFidelityLoss()
        device = next(self.backbone.parameters()).device
        if self._shared_regression_head is not None:
            self._shared_regression_head.to(device=device, dtype=torch.float32)
        if self.use_task_regression_heads:
            self.task_regression_heads.to(device=device, dtype=torch.float32)
        self._head_route_mode = "task"
        self._active_head_task_idx = self.current_task_idx
        self._external_head_weights: Optional[torch.Tensor] = None
        self._external_head_fuse_parameters = False
        self._last_normalized_features: Optional[torch.Tensor] = None
        self.set_regression_head_trainable(True)

    @staticmethod
    def _head_name(task_idx: int) -> str:
        return f"task_{int(task_idx)}"

    def _build_regression_head(self) -> nn.Module:
        # 头部先做固定 L2Norm，只保留标准化，不引入可学习仿射参数。
        return nn.Sequential(
            L2Norm(),
            nn.Linear(self.config.hidden_size, 1024, bias=False),
            nn.GELU(),
            nn.Linear(1024, 1, bias=False),
        )

    def _get_head_module(self, task_idx: int) -> nn.Module:
        if not self.use_task_regression_heads:
            return self._shared_regression_head
        head_name = self._head_name(task_idx)
        if head_name not in self.task_regression_heads:
            raise KeyError(f"Unknown regression head `{head_name}`")
        return self.task_regression_heads[head_name]

    @property
    def regression_head(self) -> nn.Module:
        if self.use_task_regression_heads:
            return self.task_regression_heads[self._head_name(self.current_task_idx)]
        return self._shared_regression_head

    def _normalize_regression_features(self, features: torch.Tensor) -> torch.Tensor:
        # 归一化已下放到回归头首层的 L2Norm，这里只确保 float32（autocast 关闭下数值稳定）。
        return features.to(dtype=torch.float32)

    def _head_output(self, head: nn.Module, normalized_features: torch.Tensor) -> torch.Tensor:
        head_device = next(head.parameters()).device
        return head(normalized_features.to(device=head_device, dtype=normalized_features.dtype)).squeeze(-1)

    def get_last_normalized_features(self) -> Optional[torch.Tensor]:
        return self._last_normalized_features

    def predict_task_head_from_features(self, normalized_features: torch.Tensor, task_idx: int) -> torch.Tensor:
        return self._head_output(self._get_head_module(int(task_idx)), normalized_features)

    def predict_task_head_matrix(
        self,
        normalized_features: torch.Tensor,
        task_indices: Optional[list[int]] = None,
    ) -> torch.Tensor:
        if not self.use_task_regression_heads:
            return self._head_output(self.regression_head, normalized_features).unsqueeze(-1)
        if task_indices is None:
            task_indices = list(range(self.current_task_idx + 1))
        head_preds = [
            self.predict_task_head_from_features(normalized_features, int(task_idx))
            for task_idx in task_indices
        ]
        return torch.stack(head_preds, dim=-1)

    def uses_task_heads(self) -> bool:
        return self.use_task_regression_heads

    def export_task_regression_heads_state(self) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
        if not self.use_task_regression_heads:
            return None
        return {
            head_name: {key: value.detach().cpu() for key, value in head.state_dict().items()}
            for head_name, head in self.task_regression_heads.items()
        }

    def load_task_regression_heads_state(self, state: Optional[Dict[str, Dict[str, torch.Tensor]]]) -> None:
        if not self.use_task_regression_heads:
            return
        for head_name, head_state in state.items():
            self.task_regression_heads[head_name].load_state_dict(head_state)

    def set_head_route_task(self, task_idx: int) -> None:
        self._head_route_mode = "task"
        self._active_head_task_idx = int(task_idx)
        self._external_head_weights = None
        self._external_head_fuse_parameters = False

    def set_head_route_external_weights(self, class_weights: torch.Tensor, fuse_parameters: bool = False) -> None:
        if not torch.is_tensor(class_weights):
            raise TypeError("class_weights must be a torch.Tensor")
        self._head_route_mode = "external"
        self._external_head_weights = class_weights.detach()
        self._external_head_fuse_parameters = bool(fuse_parameters)

    def clear_head_route(self) -> None:
        self.set_head_route_task(self.current_task_idx)

    def _fuse_head_parameters_forward(self, normalized_features: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
        if not self.use_task_regression_heads:
            return self._head_output(self.regression_head, normalized_features)
        head_names = [self._head_name(task_idx) for task_idx in range(self.current_task_idx + 1)]
        head_modules = [self.task_regression_heads[name] for name in head_names]
        if not all(isinstance(head, nn.Linear) for head in head_modules):
            stacked_preds = self.predict_task_head_matrix(normalized_features)
            sample_weights = class_weights.to(device=stacked_preds.device, dtype=stacked_preds.dtype)
            return (stacked_preds * sample_weights).sum(dim=-1)
        sample_weights = class_weights.to(device=normalized_features.device, dtype=normalized_features.dtype)
        stacked_weights = torch.stack(
            [
                head.weight.to(device=normalized_features.device, dtype=normalized_features.dtype)
                for head in head_modules
            ],
            dim=0,
        ).squeeze(1)
        fused_weight = torch.einsum("bt,ti->bi", sample_weights, stacked_weights)
        return (normalized_features * fused_weight).sum(dim=-1)

    def set_regression_head_trainable(self, trainable: bool) -> None:
        target_state = bool(trainable)
        if self.use_task_regression_heads:
            active_head_name = self._head_name(self.current_task_idx)
            for head_name, head in self.task_regression_heads.items():
                head_trainable = target_state and head_name == active_head_name
                for param in head.parameters():
                    param.requires_grad = head_trainable
        else:
            for param in self._shared_regression_head.parameters():
                param.requires_grad = target_state
        state_text = "trainable" if target_state else "frozen"
        print(f"Regression head set to {state_text}")

    def forward(self, **kwargs):
        attention_mask = kwargs['attention_mask']
        kwargs.pop('target_vals', None)
        kwargs.pop('is_replay', None)
        kwargs.pop('task_idx', None)
        kwargs.pop('gt_scores', None)
        kwargs.pop('replay_scores', None)
        kwargs.pop('sample_types', None)
        kwargs.pop('source_idx', None)
        kwargs['output_hidden_states'] = True
        outputs = self.backbone(**kwargs)
        hidden_states = outputs.hidden_states[-1]
        if self.config.padding_side == 'left':
            final_hidden_states = hidden_states[:, -1, :]
        elif self.config.padding_side == 'right':
            batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
            last_token_indices = attention_mask.sum(dim=1) - 1
            final_hidden_states = hidden_states[batch_indices, last_token_indices]
        else:
            raise NotImplementedError

        with torch.autocast(device_type=final_hidden_states.device.type, enabled=False):
            normalized_features = self._normalize_regression_features(final_hidden_states)
            self._last_normalized_features = normalized_features
            if not self.use_task_regression_heads:
                preds = self._head_output(self.regression_head, normalized_features)
            elif self._head_route_mode == "task":
                preds = self._head_output(self._get_head_module(self._active_head_task_idx), normalized_features)
            elif self._head_route_mode == "external":
                if self._external_head_weights is None:
                    raise RuntimeError("External head weights were not set before external head routing.")
                expected_heads = self.current_task_idx + 1
                if self._external_head_weights.dim() != 2 or self._external_head_weights.shape[0] != normalized_features.shape[0] or self._external_head_weights.shape[1] != expected_heads:
                    raise ValueError(
                        f"Invalid external head weight shape={tuple(self._external_head_weights.shape)}; "
                        f"expected ({normalized_features.shape[0]}, {expected_heads})"
                    )
                if self._external_head_fuse_parameters:
                    preds = self._fuse_head_parameters_forward(normalized_features, self._external_head_weights)
                else:
                    stacked_preds = self.predict_task_head_matrix(normalized_features)
                    sample_weights = self._external_head_weights.to(device=stacked_preds.device, dtype=stacked_preds.dtype)
                    preds = (stacked_preds * sample_weights).sum(dim=-1)
            else:
                raise ValueError(f"Unsupported head route mode `{self._head_route_mode}`")

        gate_vals = None
        gate_logits = None
        if hasattr(self.backbone, "get_last_gate_values"):
            gate_raw = self.backbone.get_last_gate_values()
            if gate_raw is not None:
                gate_vals = gate_raw.to(device=preds.device, dtype=preds.dtype)
        if hasattr(self.backbone, "get_last_gate_logits"):
            gate_logits_raw = self.backbone.get_last_gate_logits()
            if gate_logits_raw is not None:
                gate_logits = gate_logits_raw.to(device=preds.device, dtype=torch.float32)

        return {
            'logits': preds,
            'gate_vals': gate_vals,
            'gate_logits': gate_logits,
        }

    def gradient_checkpointing_enable(self, **kwargs):
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(**kwargs)
            if not getattr(self.config, "vit_gradient_checkpointing", False):
                self._set_vit_gradient_checkpointing(enabled=False)
        else:
            raise NotImplementedError("Base model does not support gradient checkpointing")

    def gradient_checkpointing_disable(self, **kwargs):
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable(**kwargs)
        else:
            raise NotImplementedError("Base model does not support gradient checkpointing")

    def _set_vit_gradient_checkpointing(self, enabled: bool):
        candidates = []

        visual = getattr(self.backbone, "visual", None)
        if visual is not None:
            candidates.append(visual)

        model_obj = getattr(self.backbone, "model", None)
        model_visual = getattr(model_obj, "visual", None) if model_obj is not None else None
        if model_visual is not None:
            candidates.append(model_visual)

        for module in {id(m): m for m in candidates}.values():
            if enabled and hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable()
            elif (not enabled) and hasattr(module, "gradient_checkpointing_disable"):
                module.gradient_checkpointing_disable()
