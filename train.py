import json
import math
import os
import random
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import HfArgumentParser, Trainer, TrainingArguments, enable_full_determinism, set_seed

from src.backbones import make_backbone
from src.collator import make_collator
from src.config import RIQAConfig
from src.dataset import (
    CyclingBatchSampler,
    Dataset,
    DatasetConfig,
    DatasetProcessor,
)
from src.image_gate import ImageGateClassifier, is_image_gate_source
from src.model import RIQA
from src.utils import load_checkpoint, save_checkpoint
from src.utils import save_gate_checkpoint

SUPPORTED_METHODS = {
    "single",
    "cl_single",
    "cl_er",
    "cl_multi",
    "cl_multi_o",
    "cl_multi_sd",
    "cl_singlemr_kg",
    "cl_singlemr_lwf_kg",
    "cl_mutimr_kg",
    "cs_lora",
    "cs_lora_lwf",
    "joint_learning",
}


def _configure_runtime_training_features(model: RIQA, cfg: RIQAConfig) -> None:
    if bool(getattr(cfg, "gradient_checkpointing", False)):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            print("[WARN] gradient_checkpointing requested, but model does not support it")
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


def _save_model_checkpoint(model: RIQA, output_dir: Optional[str]) -> None:
    if output_dir is None:
        return
    save_checkpoint(type("TrainerProxy", (), {"model": model})(), output_dir)


def _save_gate_only_checkpoint(model: RIQA, output_dir: Optional[str], gate_source: str) -> None:
    if output_dir is None:
        return
    save_gate_checkpoint(type("TrainerProxy", (), {"model": model})(), output_dir, gate_source)


def _save_image_gate_checkpoint(
    gate_model: ImageGateClassifier,
    output_dir: Optional[str],
    gate_source: str,
) -> None:
    if output_dir is None:
        return
    gate_source = str(gate_source).strip().lower()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "gate_state": gate_model.export_gate_state(),
    }
    checkpoint_path = output_path / f"gate__{gate_source}"
    torch.save(payload, checkpoint_path)
    print(f"Saved image-only gate checkpoint to {checkpoint_path} (source={gate_source})")


def _save_replay_buffer_json(replay_dataset: Optional[Dataset], output_dir: Optional[str]) -> Optional[str]:
    if replay_dataset is None or output_dir is None or len(replay_dataset) <= 0:
        return None

    replay_rows: List[Dict[str, object]] = []
    for sample_id in replay_dataset.item_list:
        sample = replay_dataset.sample_map[sample_id]
        replay_rows.append(
            {
                "images": [str(sample["image_path"])],
                "label": float(sample["target_val"]),
                "gt_score": float(sample.get("gt_score", sample["target_val"])),
                "replay_score": float(sample.get("replay_score", sample["target_val"])),
                "messages": sample.get("messages", []),
                "task_idx": int(sample.get("task_idx", 0)),
                "source_idx": int(sample.get("source_idx", sample.get("task_idx", 0))),
                "source_name": str(sample.get("source_name", f"task_{int(sample.get('task_idx', 0))}")),
                "sample_index": int(sample.get("sample_index", 0)),
            }
        )

    output_path = Path(output_dir) / "replay_buffer_train.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(replay_rows, f, ensure_ascii=False, indent=2)
    print(f"[PREP][replay] saved replay buffer json: {output_path}")
    return str(output_path)


def _build_lwf_teacher_model(cfg: RIQAConfig, model: RIQA) -> Optional[RIQA]:
    method = str(getattr(cfg, "cl_method", "")).strip().lower()
    current_task_idx = int(getattr(cfg, "cl_task_idx", 0))
    if method not in {"cl_singlemr_lwf_kg", "cs_lora_lwf"} or current_task_idx <= 0:
        return None
    if method == "cs_lora_lwf":
        return None
    if not getattr(cfg, "checkpoint", None):
        raise ValueError(f"{method} requires --checkpoint when cl_task_idx > 0.")
    teacher_model = deepcopy(model)
    if hasattr(teacher_model, "gradient_checkpointing_disable"):
        teacher_model.gradient_checkpointing_disable()
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
    return teacher_model


def _load_current_task_distill_targets(
    distill_sources: Optional[str],
    *,
    en_print: bool = True,
) -> Dict[int, Dict[int, float]]:
    if distill_sources is None or str(distill_sources).strip() == "":
        return {}

    task_to_pred: Dict[int, Dict[int, float]] = {}
    entries = [x.strip() for x in str(distill_sources).split(";") if x.strip()]
    next_task_idx = 0

    for entry in entries:
        parts = [x.strip() for x in entry.split("|")]
        if len(parts) == 1:
            with open(parts[0], "r", encoding="utf-8") as f:
                rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f"Embedded current_task_distill_sources entry must be a list json: {parts[0]}")
            for row_idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                try:
                    task_idx = int(row.get("task_idx", next_task_idx))
                    sample_idx = int(row.get("sample_index", row_idx))
                    replay_score = float(row.get("replay_score"))
                except (TypeError, ValueError):
                    continue
                task_to_pred.setdefault(task_idx, {})[sample_idx] = replay_score
            if task_to_pred:
                next_task_idx = max(next_task_idx, max(task_to_pred.keys()) + 1)
            continue

        if len(parts) != 2:
            raise ValueError(
                f"Invalid current_task_distill_sources entry: `{entry}`. "
                "Expected `pred_json|source_json` or `replay_source.json`."
            )

        pred_path, source_json = parts
        with open(pred_path, "r", encoding="utf-8") as f:
            pred_rows = json.load(f)
        with open(source_json, "r", encoding="utf-8") as f:
            source_rows = json.load(f)
        if not isinstance(pred_rows, list) or not isinstance(source_rows, list):
            raise ValueError(f"current_task_distill_sources must be list jsons: {entry}")

        index_to_pred: Dict[int, float] = {}
        for rec in pred_rows:
            if not isinstance(rec, dict):
                continue
            idx = rec.get("index")
            pred = rec.get("pred")
            if idx is None or pred is None or not isinstance(idx, int):
                continue
            if idx < 0 or idx >= len(source_rows):
                continue
            try:
                index_to_pred[idx] = float(pred)
            except (TypeError, ValueError):
                continue

        task_to_pred[next_task_idx] = index_to_pred
        next_task_idx += 1

    if en_print:
        summary = ", ".join(f"task_{task_idx}:{len(index_map)}" for task_idx, index_map in sorted(task_to_pred.items()))
        print(f"[PREP][cs_lora_lwf] loaded offline current-task distill targets [{summary}]")
    return task_to_pred


def _compute_stage1_distill_loss(
    cfg: RIQAConfig,
    model: RIQA,
    preds: torch.Tensor,
    teacher_scores: torch.Tensor,
    use_mse: Optional[bool] = None,
) -> torch.Tensor:
    if use_mse is None:
        use_mse = bool(getattr(cfg, "distill_use_mse", True))
    if bool(use_mse):
        return F.mse_loss(preds.reshape(-1).float(), teacher_scores.reshape(-1).float())
    return model.loss_fct(preds, teacher_scores)


def _resolve_gate_training_sources(cfg: RIQAConfig) -> List[str]:
    raw_value = str(getattr(cfg, "gate_feature_source", "no_lora"))
    entries = [item.strip().lower() for item in raw_value.split(",") if item.strip()]
    if not entries:
        raise ValueError("gate_feature_source must not be empty.")
    valid = {"no_lora", "shared_only", "qwen3_vl_embedding_2b", "scnn"}
    invalid = [item for item in entries if item not in valid]
    if invalid:
        raise ValueError(
            f"Unsupported gate_feature_source={raw_value}. Expected a comma-separated subset of no_lora,shared_only,qwen3_vl_embedding_2b,scnn"
        )
    resolved: List[str] = []
    for item in entries:
        if item not in resolved:
            resolved.append(item)
    return resolved

def _stage_epochs(cfg: RIQAConfig, stage_name: str) -> int:
    if stage_name == "stage1":
        # task0 可单独指定 stage1 轮数（默认 3），其余任务用 stage1_epochs（默认 2）。
        if int(getattr(cfg, "cl_task_idx", 0)) == 0 and getattr(cfg, "stage1_task0_epochs", None) is not None:
            return int(cfg.stage1_task0_epochs)
        return int(cfg.stage1_epochs if cfg.stage1_epochs is not None else cfg.epochs)
    if stage_name == "stage2":
        return int(cfg.stage2_epochs if cfg.stage2_epochs is not None else cfg.epochs)
    if stage_name == "gate":
        return int(cfg.gate_epochs if cfg.gate_epochs is not None else cfg.epochs)
    return int(cfg.epochs)


def _stage_lr(cfg: RIQAConfig, stage_name: str) -> float:
    if stage_name == "gate":
        return float(cfg.gate_lr)
    return float(cfg.lr)


def _build_source_subset(dataset: Dataset, indices: List[int]) -> Subset:
    if not indices:
        raise ValueError("Subset indices must be non-empty.")
    return Subset(dataset, list(indices))


def _group_dataset_indices_by_task(dataset: Dataset) -> Dict[int, List[int]]:
    task_to_indices: Dict[int, List[int]] = {}
    for local_idx, sample_id in enumerate(dataset.item_list):
        sample = dataset.sample_map[sample_id]
        task_idx = int(sample.get("task_idx", 0))
        task_to_indices.setdefault(task_idx, []).append(local_idx)
    return task_to_indices

def _num_batches_for_size(size: int, batch_size: int, drop_last: bool) -> int:
    if size <= 0:
        return 0
    if drop_last:
        return size // batch_size
    return math.ceil(size / float(batch_size))


def _image_gate_collate(batch: List[dict]) -> Dict[str, object]:
    return {
        "images": [item["image"] for item in batch],
        "task_idx": torch.tensor([int(item["task_idx"]) for item in batch], dtype=torch.long),
    }


class RegressionTrainer(Trainer):
    def __init__(
        self,
        *args,
        cfg: RIQAConfig,
        stage_name: str,
        route_task_idx: Optional[int] = None,
        auxiliary_replay_dataset: Optional[Dataset] = None,
        lwf_teacher_model: Optional[RIQA] = None,
        offline_current_task_distill_targets: Optional[Dict[int, Dict[int, float]]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.stage_name = str(stage_name)
        self.route_task_idx = route_task_idx
        self.auxiliary_replay_dataset = auxiliary_replay_dataset
        self.lwf_teacher_model = lwf_teacher_model
        self.offline_current_task_distill_targets = {
            int(task_idx): {int(sample_idx): float(pred) for sample_idx, pred in index_map.items()}
            for task_idx, index_map in (offline_current_task_distill_targets or {}).items()
        }
        self._auxiliary_train_loaders: Dict[str, DataLoader] = {}
        self._auxiliary_train_iters: Dict[str, object] = {}
        self._auxiliary_meta: Dict[str, Dict[str, object]] = {}
        self._primary_loader_key: Optional[str] = None

    def _make_cycling_dataloader(self, dataset, seed_offset: int = 0, batch_size_override: Optional[int] = None):
        batch_size = (
            int(batch_size_override)
            if batch_size_override is not None
            else getattr(self, "_train_batch_size", self.args.train_batch_size)
        )
        batch_sampler = CyclingBatchSampler(
            dataset=dataset,
            batch_size=batch_size,
            seed=int(getattr(self.args, "data_seed", self.args.seed)) + int(seed_offset),
            drop_last=bool(getattr(self.args, "dataloader_drop_last", False)),
        )

        dataloader_kwargs = {
            "dataset": dataset,
            "batch_sampler": batch_sampler,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
        }
        if self.args.dataloader_num_workers > 0:
            dataloader_kwargs["persistent_workers"] = self.args.dataloader_persistent_workers
            prefetch_factor = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch_factor is not None:
                dataloader_kwargs["prefetch_factor"] = prefetch_factor

        return self.accelerator.prepare(DataLoader(**dataloader_kwargs))

    def _next_auxiliary_batch(self, loader_key: str) -> Dict[str, torch.Tensor]:
        iterator = self._auxiliary_train_iters.get(loader_key)
        if iterator is None:
            iterator = iter(self._auxiliary_train_loaders[loader_key])
            self._auxiliary_train_iters[loader_key] = iterator

        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(self._auxiliary_train_loaders[loader_key])
            self._auxiliary_train_iters[loader_key] = iterator
            batch = next(iterator)
        return self._prepare_inputs(batch)

    def _collate_merged_raw_batches(self, prepared_batches: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        mega_raw_batch = []
        for batch in prepared_batches:
            mega_raw_batch.extend(list(batch.get("raw_batch", [])))
        if not mega_raw_batch:
            raise ValueError("Expected at least one raw batch to merge.")
        return self._prepare_inputs(self.data_collator(mega_raw_batch))

    def _collate_from_raw_batch(self, raw_batch: List[dict]) -> Dict[str, torch.Tensor]:
        if not raw_batch:
            raise ValueError("Expected at least one raw sample to collate.")
        return self._prepare_inputs(self.data_collator(raw_batch))

    @staticmethod
    def _build_shared_only_class_weights(
        batch_size: int,
        num_tasks: int,
        *,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, num_tasks, dtype=torch.float32, device=device)

    @staticmethod
    def _build_task_class_weights(
        task_indices: List[int],
        num_tasks: int,
        *,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        class_weights = torch.zeros(len(task_indices), num_tasks, dtype=torch.float32, device=device)
        if task_indices:
            rows = torch.arange(len(task_indices), device=device)
            cols = torch.tensor(task_indices, dtype=torch.long, device=device)
            class_weights[rows, cols] = 1.0
        return class_weights

    def _build_stage1_single_forward_batch(
        self,
        current_batch: Dict[str, torch.Tensor],
        ordered_replay_keys: List[str],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, object]]:
        num_tasks = int(getattr(self.cfg, "cl_task_idx", 0)) + 1
        mega_raw_batch: List[dict] = []
        class_weights_chunks: List[torch.Tensor] = []
        replay_batches: Dict[str, Dict[str, torch.Tensor]] = {}
        meta: Dict[str, object] = {
            "current_range": (0, 0),
            "distill_ranges": [],
        }

        current_raw_batch = list(current_batch.get("raw_batch", []))
        current_start = len(mega_raw_batch)
        mega_raw_batch.extend(current_raw_batch)
        current_end = len(mega_raw_batch)
        class_weights_chunks.append(
            self._build_shared_only_class_weights(len(current_raw_batch), num_tasks)
        )
        meta["current_range"] = (current_start, current_end)

        for loader_key in ordered_replay_keys:
            replay_batch = self._next_auxiliary_batch(loader_key)
            replay_batches[loader_key] = replay_batch
            replay_meta = self._auxiliary_meta[loader_key]
            replay_task_idx = int(replay_meta["task_idx"])
            replay_raw_batch = list(replay_batch.get("raw_batch", []))

            if bool(getattr(self.cfg, "enable_stage1_distill", True)):
                distill_start = len(mega_raw_batch)
                mega_raw_batch.extend(replay_raw_batch)
                distill_end = len(mega_raw_batch)
                class_weights_chunks.append(
                    self._build_task_class_weights([replay_task_idx] * len(replay_raw_batch), num_tasks)
                )
                meta["distill_ranges"].append(
                    {
                        "task_idx": replay_task_idx,
                        "range": (distill_start, distill_end),
                    }
                )

        mega_inputs = self._collate_from_raw_batch(mega_raw_batch)
        class_weights = torch.cat(class_weights_chunks, dim=0)
        if class_weights.shape[0] != len(mega_raw_batch):
            raise RuntimeError(
                f"Stage1 mega-batch route weight size mismatch: weights={class_weights.shape[0]}, batch={len(mega_raw_batch)}"
            )
        meta["replay_batches"] = replay_batches
        return mega_inputs, class_weights, meta

    def _build_cs_lora_lwf_single_forward_batch(
        self,
        current_batch: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, object]]:
        num_tasks = int(getattr(self.cfg, "cl_task_idx", 0)) + 1
        current_task_idx = int(getattr(self.cfg, "cl_task_idx", 0))
        mega_raw_batch: List[dict] = []
        class_weights_chunks: List[torch.Tensor] = []
        meta: Dict[str, object] = {
            "current_range": (0, 0),
            "distill_ranges": [],
        }

        current_raw_batch = list(current_batch.get("raw_batch", []))
        current_start = len(mega_raw_batch)
        mega_raw_batch.extend(current_raw_batch)
        current_end = len(mega_raw_batch)
        class_weights_chunks.append(
            self._build_shared_only_class_weights(len(current_raw_batch), num_tasks)
        )
        meta["current_range"] = (current_start, current_end)

        for hist_task_idx in range(current_task_idx):
            distill_start = len(mega_raw_batch)
            mega_raw_batch.extend(current_raw_batch)
            distill_end = len(mega_raw_batch)
            class_weights_chunks.append(
                self._build_task_class_weights([hist_task_idx] * len(current_raw_batch), num_tasks)
            )
            meta["distill_ranges"].append(
                {
                    "task_idx": hist_task_idx,
                    "range": (distill_start, distill_end),
                }
            )

        mega_inputs = self._collate_from_raw_batch(mega_raw_batch)
        class_weights = torch.cat(class_weights_chunks, dim=0)
        if class_weights.shape[0] != len(mega_raw_batch):
            raise RuntimeError(
                f"cs_lora_lwf mega-batch route weight size mismatch: weights={class_weights.shape[0]}, batch={len(mega_raw_batch)}"
            )
        return mega_inputs, class_weights, meta

    def _configure_task_replay_loaders(self, *, expected_stage: str, seed_base: int, batch_size_override: Optional[int] = None) -> None:
        if self.stage_name != expected_stage or self.auxiliary_replay_dataset is None or len(self.auxiliary_replay_dataset) <= 0:
            return
        if self._auxiliary_meta:
            return

        task_to_name: Dict[int, str] = {}
        task_to_indices = _group_dataset_indices_by_task(self.auxiliary_replay_dataset)
        for sample_id in self.auxiliary_replay_dataset.item_list:
            sample = self.auxiliary_replay_dataset.sample_map[sample_id]
            task_idx = int(sample.get("task_idx", 0))
            task_to_name.setdefault(task_idx, str(sample.get("source_name", f"task_{task_idx}")))

        for order_idx, task_idx in enumerate(sorted(task_to_indices.keys())):
            loader_key = f"replay_task_{task_idx}"
            subset = _build_source_subset(self.auxiliary_replay_dataset, task_to_indices[task_idx])
            self._auxiliary_train_loaders[loader_key] = self._make_cycling_dataloader(
                dataset=subset,
                seed_offset=seed_base + order_idx,
                batch_size_override=batch_size_override,
            )
            self._auxiliary_meta[loader_key] = {
                "task_idx": task_idx,
                "source_name": task_to_name[task_idx],
            }

    def _configure_joint_learning_loaders(self) -> Optional[DataLoader]:
        if self.stage_name != "legacy":
            return None
        if str(getattr(self.cfg, "cl_method", "")).strip().lower() != "joint_learning":
            return None
        if not isinstance(self.train_dataset, Dataset):
            return None
        if len(getattr(self.train_dataset, "indices_by_source", {})) <= 1:
            return None
        if self._primary_loader_key is not None:
            return self._auxiliary_train_loaders[self._primary_loader_key]

        batch_size = getattr(self, "_train_batch_size", self.args.train_batch_size)
        drop_last = bool(getattr(self.args, "dataloader_drop_last", False))
        source_batch_counts = {
            int(source_idx): _num_batches_for_size(len(indices), batch_size, drop_last)
            for source_idx, indices in self.train_dataset.indices_by_source.items()
            if indices
        }
        if not source_batch_counts:
            return None

        primary_source_idx = max(source_batch_counts.items(), key=lambda item: (item[1], -item[0]))[0]

        for order_idx, source_idx in enumerate(sorted(source_batch_counts.keys())):
            loader_key = f"source_{source_idx}"
            subset = _build_source_subset(self.train_dataset, self.train_dataset.indices_by_source[source_idx])
            self._auxiliary_train_loaders[loader_key] = self._make_cycling_dataloader(
                dataset=subset,
                seed_offset=2000 + order_idx,
            )
            self._auxiliary_meta[loader_key] = {
                "source_idx": source_idx,
                "source_name": self.train_dataset.source_names.get(source_idx, f"source_{source_idx}"),
            }
            if source_idx == primary_source_idx:
                self._primary_loader_key = loader_key

        if self._primary_loader_key is None:
            return None
        return self._auxiliary_train_loaders[self._primary_loader_key]

    def _compute_stage1_separate_loss(
        self,
        model: RIQA,
        inputs: Dict[str, torch.Tensor],
    ):
        ordered_replay_keys = sorted(
            self._auxiliary_meta.keys(),
            key=lambda key: int(self._auxiliary_meta[key]["task_idx"]),
        )
        ordered_replay_task_indices = [int(self._auxiliary_meta[key]["task_idx"]) for key in ordered_replay_keys]
        distill_loss_by_task: Dict[int, List[torch.Tensor]] = {int(task_idx): [] for task_idx in ordered_replay_task_indices}

        mega_inputs, class_weights, stage1_meta = self._build_stage1_single_forward_batch(
            current_batch=inputs,
            ordered_replay_keys=ordered_replay_keys,
        )
        model_inputs = dict(mega_inputs)
        model_inputs.pop("raw_batch", None)

        model.backbone.set_route_external_class_weights(class_weights)
        outputs = model(**model_inputs)
        logits = outputs["logits"]

        current_start, current_end = stage1_meta["current_range"]
        current_logits = logits[current_start:current_end]
        current_gt = mega_inputs["gt_scores"][current_start:current_end].to(device=logits.device, dtype=torch.float32)
        current_loss = model.loss_fct(current_logits, current_gt)

        for distill_entry in stage1_meta["distill_ranges"]:
            replay_task_idx = int(distill_entry["task_idx"])
            distill_start, distill_end = distill_entry["range"]
            distill_logits = logits[distill_start:distill_end]
            replay_teacher = mega_inputs["replay_scores"][distill_start:distill_end].to(
                device=logits.device,
                dtype=torch.float32,
            )
            replay_valid_mask = ~torch.isnan(replay_teacher)
            if replay_valid_mask.any():
                distill_loss_by_task[replay_task_idx].append(
                    float(getattr(self.cfg, "lambda_distill", 1.0))
                    * _compute_stage1_distill_loss(
                        cfg=self.cfg,
                        model=model,
                        preds=distill_logits[replay_valid_mask],
                        teacher_scores=replay_teacher[replay_valid_mask],
                        use_mse=bool(getattr(self.cfg, "distill_use_mse", True)),
                    )
                )

        distill_loss_terms: List[torch.Tensor] = []
        for task_idx in ordered_replay_task_indices:
            distill_terms = distill_loss_by_task[int(task_idx)]
            if distill_terms:
                distill_loss_terms.extend(distill_terms)

        total_loss = current_loss
        if distill_loss_terms:
            total_loss = total_loss + torch.stack(distill_loss_terms).mean()

        model.backbone.set_route_shared_only()
        current_outputs = {
            key: value[current_start:current_end] if torch.is_tensor(value) and value.shape[:1] == logits.shape[:1] else value
            for key, value in outputs.items()
        }
        return total_loss, current_outputs

    def _compute_cl_er_loss(
        self,
        model: RIQA,
        inputs: Dict[str, torch.Tensor],
    ):
        ordered_replay_keys = sorted(
            self._auxiliary_meta.keys(),
            key=lambda key: int(self._auxiliary_meta[key]["task_idx"]),
        )

        current_raw_batch = list(inputs.get("raw_batch", []))
        mega_raw_batch: List[dict] = list(current_raw_batch)
        current_start = 0
        current_end = len(current_raw_batch)
        replay_ranges: List[Tuple[int, int]] = []

        for loader_key in ordered_replay_keys:
            replay_batch = self._next_auxiliary_batch(loader_key)
            replay_raw_batch = list(replay_batch.get("raw_batch", []))
            replay_start = len(mega_raw_batch)
            mega_raw_batch.extend(replay_raw_batch)
            replay_end = len(mega_raw_batch)
            replay_ranges.append((replay_start, replay_end))

        mega_inputs = self._collate_from_raw_batch(mega_raw_batch)
        model_inputs = dict(mega_inputs)
        model_inputs.pop("raw_batch", None)
        outputs = model(**model_inputs)
        logits = outputs["logits"]

        current_logits = logits[current_start:current_end]
        current_gt = mega_inputs["gt_scores"][current_start:current_end].to(device=logits.device, dtype=torch.float32)
        current_loss = model.loss_fct(current_logits, current_gt)

        replay_loss_terms: List[torch.Tensor] = []
        for replay_start, replay_end in replay_ranges:
            replay_logits = logits[replay_start:replay_end]
            replay_gt = mega_inputs["gt_scores"][replay_start:replay_end].to(device=logits.device, dtype=torch.float32)
            replay_loss_terms.append(model.loss_fct(replay_logits, replay_gt))

        total_loss = current_loss
        if replay_loss_terms:
            total_loss = total_loss + torch.stack(replay_loss_terms).mean()

        current_outputs = {
            key: value[current_start:current_end] if torch.is_tensor(value) and value.shape[:1] == logits.shape[:1] else value
            for key, value in outputs.items()
        }
        return total_loss, current_outputs

    def _compute_cs_lora_lwf_loss(
        self,
        model: RIQA,
        inputs: Dict[str, torch.Tensor],
    ):
        current_task_idx = int(getattr(self.cfg, "cl_task_idx", 0))
        teacher_model = self.lwf_teacher_model
        offline_targets = self.offline_current_task_distill_targets
        restore_shared_route = True

        model_inputs = dict(inputs)
        model_inputs.pop("raw_batch", None)
        if hasattr(model.backbone, "set_gate_output_enabled"):
            model.backbone.set_gate_output_enabled(False)
        try:
            if current_task_idx <= 0 or (teacher_model is None and not offline_targets):
                model.backbone.set_route_shared_only()
                outputs = model(**model_inputs)
                logits = outputs["logits"]
                gt_scores = inputs["gt_scores"].to(device=logits.device, dtype=torch.float32)
                current_loss = model.loss_fct(logits, gt_scores)
                return current_loss, outputs

            mega_inputs, class_weights, stage1_meta = self._build_cs_lora_lwf_single_forward_batch(
                current_batch=inputs,
            )
            mega_model_inputs = dict(mega_inputs)
            mega_model_inputs.pop("raw_batch", None)

            model.backbone.set_route_external_class_weights(class_weights)
            restore_shared_route = False
            outputs = model(**mega_model_inputs)
            logits = outputs["logits"]

            current_start, current_end = stage1_meta["current_range"]
            current_logits = logits[current_start:current_end]
            gt_scores = mega_inputs["gt_scores"][current_start:current_end].to(device=logits.device, dtype=torch.float32)
            current_loss = model.loss_fct(current_logits, gt_scores)

            lambda_lwf = float(getattr(self.cfg, "lambda_lwf", 1.0))
            distill_terms: List[torch.Tensor] = []
            current_raw_batch = list(inputs.get("raw_batch", []))
            use_offline_targets = bool(offline_targets)
            if not use_offline_targets:
                teacher_device = next(teacher_model.parameters()).device
                target_device = logits.device
                if teacher_device != target_device:
                    teacher_model.to(target_device)
                teacher_model.eval()
                if hasattr(teacher_model.backbone, "set_gate_output_enabled"):
                    teacher_model.backbone.set_gate_output_enabled(False)
                teacher_inputs = dict(inputs)
                teacher_inputs.pop("raw_batch", None)
            for distill_entry in stage1_meta["distill_ranges"]:
                hist_task_idx = int(distill_entry["task_idx"])
                distill_start, distill_end = distill_entry["range"]
                hist_logits = logits[distill_start:distill_end]
                if use_offline_targets:
                    teacher_pred_map = offline_targets.get(hist_task_idx, {})
                    teacher_values: List[float] = []
                    for sample in current_raw_batch:
                        sample_idx = int(sample.get("sample_index", -1)) if isinstance(sample, dict) else -1
                        if sample_idx not in teacher_pred_map:
                            raise KeyError(
                                f"Missing offline distill target for hist_task_idx={hist_task_idx}, sample_index={sample_idx}"
                            )
                        teacher_values.append(float(teacher_pred_map[sample_idx]))
                    teacher_logits = torch.tensor(teacher_values, device=hist_logits.device, dtype=torch.float32)
                else:
                    with torch.no_grad():
                        teacher_model.backbone.set_route_task(hist_task_idx)
                        teacher_outputs = teacher_model(**teacher_inputs)
                        teacher_logits = teacher_outputs["logits"].detach()
                distill_terms.append(
                    lambda_lwf
                    * _compute_stage1_distill_loss(
                        cfg=self.cfg,
                        model=model,
                        preds=hist_logits,
                        teacher_scores=teacher_logits,
                        use_mse=bool(getattr(self.cfg, "cs_lora_lwf_distill_use_mse", False)),
                    )
                )

            total_loss = current_loss
            if distill_terms:
                total_loss = total_loss + torch.stack(distill_terms).mean()
            current_outputs = {
                key: value[current_start:current_end] if torch.is_tensor(value) and value.shape[:1] == logits.shape[:1] else value
                for key, value in outputs.items()
            }
            return total_loss, current_outputs
        finally:
            if hasattr(model.backbone, "set_gate_output_enabled"):
                model.backbone.set_gate_output_enabled(True)
            if restore_shared_route:
                model.backbone.set_route_shared_only()

    def _compute_lwf_loss(
        self,
        model: RIQA,
        inputs: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        method = str(getattr(self.cfg, "cl_method", "")).strip().lower()
        current_task_idx = int(getattr(self.cfg, "cl_task_idx", 0))
        teacher_model = self.lwf_teacher_model
        if method != "cl_singlemr_lwf_kg" or current_task_idx <= 0 or teacher_model is None:
            return None
        current_features = getattr(model, "get_last_normalized_features", lambda: None)()
        if current_features is None:
            raise RuntimeError("LwF requires cached normalized regression features from the current forward pass.")
        teacher_inputs = dict(inputs)
        teacher_inputs.pop("raw_batch", None)
        teacher_device = next(teacher_model.parameters()).device
        target_device = current_features.device
        if teacher_device != target_device:
            teacher_model.to(target_device)
        teacher_model.eval()
        if hasattr(teacher_model.backbone, "set_route_task"):
            teacher_model.backbone.set_route_task(0)
        if hasattr(teacher_model, "set_head_route_task"):
            teacher_model.set_head_route_task(max(0, current_task_idx - 1))
        with torch.no_grad():
            _ = teacher_model(**teacher_inputs)
            teacher_features = getattr(teacher_model, "get_last_normalized_features", lambda: None)()
            if teacher_features is None:
                raise RuntimeError("LwF teacher failed to cache normalized regression features.")
            hist_tasks = list(range(current_task_idx))
            teacher_preds = teacher_model.predict_task_head_matrix(teacher_features, hist_tasks).detach()
        current_preds = model.predict_task_head_matrix(current_features, hist_tasks)
        lwf_loss = current_preds.sum() * 0.0
        for task_offset in range(current_preds.shape[-1]):
            lwf_loss = lwf_loss + model.loss_fct(
                current_preds[:, task_offset],
                teacher_preds[:, task_offset],
            )
        return lwf_loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        del num_items_in_batch, kwargs
        stage_name = self.stage_name
        inputs = dict(inputs)

        if stage_name == "stage2":
            inputs.pop("raw_batch", None)
            model.backbone.set_route_task(int(self.route_task_idx))
            outputs = model(**inputs)
            logits = outputs["logits"]
            gt_scores = inputs["gt_scores"].to(device=logits.device, dtype=torch.float32)
            loss = model.loss_fct(logits, gt_scores)
        elif stage_name == "stage1":
            method = str(getattr(self.cfg, "cl_method", "")).strip().lower()
            if method == "cl_er":
                loss, outputs = self._compute_cl_er_loss(
                    model=model,
                    inputs=inputs,
                )
            elif method == "cs_lora_lwf":
                loss, outputs = self._compute_cs_lora_lwf_loss(
                    model=model,
                    inputs=inputs,
                )
            else:
                loss, outputs = self._compute_stage1_separate_loss(
                    model=model,
                    inputs=inputs,
                )
        elif stage_name == "gate":
            gate_batches = [inputs]
            ordered_replay_keys = sorted(
                self._auxiliary_meta.keys(),
                key=lambda key: int(self._auxiliary_meta[key]["task_idx"]),
            )
            for loader_key in ordered_replay_keys:
                gate_batches.append(self._next_auxiliary_batch(loader_key))
            gate_inputs = self._collate_merged_raw_batches(gate_batches)
            gate_raw_batch = gate_inputs.pop("raw_batch", None)
            gate_source = str(
                getattr(self.cfg, "_active_gate_train_source", _resolve_gate_training_sources(self.cfg)[0])
            ).strip().lower()
            model.backbone.set_active_gate_source(gate_source)
            if gate_source == "no_lora":
                model.backbone.set_route_no_lora()
            elif gate_source == "shared_only":
                model.backbone.set_route_shared_only()
            elif gate_source in {"qwen3_vl_embedding_2b", "scnn"}:
                model.backbone.set_route_no_lora()
            else:
                raise ValueError(f"Unsupported gate source `{gate_source}`")
            model.backbone.set_gate_image_batch(gate_raw_batch)
            outputs = model(**gate_inputs)
            gate_logits = outputs.get("gate_logits", None)
            if gate_logits is None:
                raise RuntimeError(
                    f"Gate stage requires gate logits for source `{gate_source}`, but the backbone returned None."
                )
            labels = gate_inputs["task_idx"].to(device=gate_logits.device, dtype=torch.long)
            loss = F.cross_entropy(gate_logits, labels)
            model.backbone.set_route_shared_only()
        elif stage_name == "legacy":
            raw_batch = inputs.pop("raw_batch", None)
            if self._primary_loader_key is not None:
                if self._primary_loader_key in self._auxiliary_meta:
                    primary_source_idx = int(self._auxiliary_meta[self._primary_loader_key]["source_idx"])
                elif raw_batch and isinstance(raw_batch[0], dict):
                    primary_source_idx = int(raw_batch[0].get("source_idx", 0))
                else:
                    primary_source_idx = 0

                primary_inputs = dict(inputs)
                if raw_batch is not None:
                    primary_inputs["raw_batch"] = raw_batch
                source_inputs_map: Dict[int, Dict[str, torch.Tensor]] = {int(primary_source_idx): primary_inputs}
                ordered_source_indices: List[int] = [int(primary_source_idx)]
                ordered_source_keys = sorted(
                    self._auxiliary_meta.keys(),
                    key=lambda key: int(self._auxiliary_meta[key]["source_idx"]),
                )
                for loader_key in ordered_source_keys:
                    if loader_key == self._primary_loader_key:
                        continue
                    source_meta = self._auxiliary_meta[loader_key]
                    source_inputs = self._next_auxiliary_batch(loader_key)
                    source_idx = int(source_meta["source_idx"])
                    source_inputs_map[source_idx] = dict(source_inputs)
                    ordered_source_indices.append(source_idx)

                merged_batches = [source_inputs_map[int(source_idx)] for source_idx in ordered_source_indices]
                mega_inputs = self._collate_merged_raw_batches(merged_batches)
                model_inputs = dict(mega_inputs)
                model_inputs.pop("raw_batch", None)
                outputs = model(**model_inputs)
                logits = outputs["logits"]
                source_indices = mega_inputs["source_idx"].to(device=logits.device, dtype=torch.long)
                gt_scores = mega_inputs["gt_scores"].to(device=logits.device, dtype=torch.float32)
                source_losses: List[torch.Tensor] = []
                for source_idx in ordered_source_indices:
                    source_mask = source_indices == int(source_idx)
                    if not source_mask.any():
                        continue
                    source_losses.append(model.loss_fct(logits[source_mask], gt_scores[source_mask]))
                loss = torch.stack(source_losses).mean()
            else:
                outputs = model(**inputs)
                logits = outputs["logits"]
                target_vals = inputs["target_vals"].to(device=logits.device, dtype=torch.float32)
                is_replay = inputs.get("is_replay", None)
                replay_mask = (
                    torch.zeros_like(target_vals, dtype=torch.bool)
                    if is_replay is None
                    else is_replay.to(device=logits.device, dtype=torch.bool)
                )
                current_mask = ~replay_mask
                if current_mask.any():
                    loss = model.loss_fct(logits[current_mask], target_vals[current_mask])
                else:
                    loss = logits.sum() * 0.0

                if replay_mask.any():
                    replay_loss = model.loss_fct(logits[replay_mask], target_vals[replay_mask])
                    loss = loss + replay_loss

                if hasattr(model, "backbone") and hasattr(model.backbone, "compute_orthogonal_loss"):
                    orth_loss = model.backbone.compute_orthogonal_loss()
                    if orth_loss is not None:
                        loss = loss + orth_loss
                lwf_loss = self._compute_lwf_loss(model=model, inputs=inputs)
                if lwf_loss is not None:
                    loss = loss + lwf_loss
        else:
            raise ValueError(f"Unsupported trainer stage_name={stage_name}")

        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if self.stage_name == "stage1":
            self._configure_task_replay_loaders(
                expected_stage="stage1",
                seed_base=1000,
                batch_size_override=int(getattr(self.cfg, "stage1_replay_batch_size", self.args.train_batch_size)),
            )
            return self._make_cycling_dataloader(dataset=self.train_dataset, seed_offset=0)

        if self.stage_name == "gate":
            self._configure_task_replay_loaders(expected_stage="gate", seed_base=3000)
            return self._make_cycling_dataloader(dataset=self.train_dataset, seed_offset=0)

        joint_loader = self._configure_joint_learning_loaders()
        if joint_loader is not None:
            return joint_loader

        return super().get_train_dataloader()

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        base_lr = float(self.args.learning_rate)
        vit_lr = getattr(self.model.config, "vit_lr", None)
        gate_lr = float(getattr(self.model.config, "gate_lr", base_lr))
        special_lr = float(vit_lr) if vit_lr is not None else base_lr

        gate_keywords = ("global_gate",)
        special_keywords = ("visual", "merger")
        no_decay_keywords = ("bias", "norm.weight", "layernorm.weight", "layer_norm.weight")

        g_gate_decay, g_gate_nodecay = [], []
        g_special_decay, g_special_nodecay = [], []
        g_other_decay, g_other_nodecay = [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            # print("detect param:", name)
            lname = name.lower()
            is_gate = any(keyword in lname for keyword in gate_keywords)
            is_special = any(keyword in lname for keyword in special_keywords)
            is_no_decay = any(keyword in lname for keyword in no_decay_keywords)

            if is_gate and is_no_decay:
                g_gate_nodecay.append(param)
            elif is_gate:
                g_gate_decay.append(param)
            elif is_special and is_no_decay:
                g_special_nodecay.append(param)
            elif is_special:
                g_special_decay.append(param)
            elif is_no_decay:
                g_other_nodecay.append(param)
            else:
                g_other_decay.append(param)

        optimizer_grouped_parameters = [
            {"params": g_gate_decay, "lr": gate_lr, "weight_decay": self.args.weight_decay},
            {"params": g_gate_nodecay, "lr": gate_lr, "weight_decay": 0.0},
            {"params": g_special_decay, "lr": special_lr, "weight_decay": self.args.weight_decay},
            {"params": g_special_nodecay, "lr": special_lr, "weight_decay": 0.0},
            {"params": g_other_decay, "lr": base_lr, "weight_decay": self.args.weight_decay},
            {"params": g_other_nodecay, "lr": base_lr, "weight_decay": 0.0},
        ]
        optimizer_grouped_parameters = [group for group in optimizer_grouped_parameters if group["params"]]

        for idx, group in enumerate(optimizer_grouped_parameters):
            print(f"[OPTIM][{self.stage_name}] group={idx} lr={group['lr']} wd={group['weight_decay']} n={len(group['params'])}")

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer


def _estimate_num_batches(cfg: RIQAConfig, dataset) -> int:
    if (
        str(getattr(cfg, "cl_method", "")).strip().lower() == "joint_learning"
        and isinstance(dataset, Dataset)
        and len(getattr(dataset, "indices_by_source", {})) > 1
    ):
        source_batch_counts = [
            _num_batches_for_size(len(indices), cfg.train_batch_size, drop_last=False)
            for indices in dataset.indices_by_source.values()
            if indices
        ]
        if source_batch_counts:
            return max(1, max(source_batch_counts))
    return max(1, math.ceil(len(dataset) / float(cfg.train_batch_size)))


def _build_training_arguments(cfg: RIQAConfig, dataset, stage_name: str) -> TrainingArguments:
    epochs = _stage_epochs(cfg, stage_name)
    base_lr = _stage_lr(cfg, stage_name)
    num_batches = _estimate_num_batches(cfg=cfg, dataset=dataset)
    steps_per_epoch = max(1, math.ceil(num_batches / max(1, int(cfg.grad_accum))))
    warmup_ratio = max(0.0, float(getattr(cfg, "warmup_ratio", 0.0)))
    trainer_output_dir = str(Path(cfg.output)) if cfg.output else os.getcwd()
    print(
        f"[TRAINER][{stage_name}] epochs={epochs}, lr={base_lr}, batches_per_epoch={num_batches}, "
        f"steps_per_epoch={steps_per_epoch}, warmup_ratio={warmup_ratio}"
    )

    return TrainingArguments(
        output_dir=trainer_output_dir,
        num_train_epochs=epochs,
        learning_rate=base_lr,
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="no",
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=cfg.train_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        dataloader_persistent_workers=True,
        seed=cfg.seed,
        data_seed=cfg.seed,
        weight_decay=0.01,
        lr_scheduler_type=str(getattr(cfg, "lr_scheduler", "cosine")).strip().lower(),
        warmup_ratio=warmup_ratio,
    )


def _run_trainer_stage(
    model: RIQA,
    cfg: RIQAConfig,
    dataset,
    collator,
    stage_name: str,
    route_task_idx: Optional[int] = None,
    auxiliary_replay_dataset: Optional[Dataset] = None,
    lwf_teacher_model: Optional[RIQA] = None,
    offline_current_task_distill_targets: Optional[Dict[int, Dict[int, float]]] = None,
) -> None:
    epochs = _stage_epochs(cfg, stage_name)
    if epochs <= 0:
        print(f"[SKIP] stage={stage_name} epochs={epochs}")
        return

    trainer = RegressionTrainer(
        model=model,
        args=_build_training_arguments(cfg=cfg, dataset=dataset, stage_name=stage_name),
        train_dataset=dataset,
        data_collator=collator,
        cfg=cfg,
        stage_name=stage_name,
        route_task_idx=route_task_idx,
        auxiliary_replay_dataset=auxiliary_replay_dataset,
        lwf_teacher_model=lwf_teacher_model,
        offline_current_task_distill_targets=offline_current_task_distill_targets,
    )
    trainer.train()


def _prepare_shared_specific_datasets(
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    current_train_dataset: Dataset,
):
    for sample_id in current_train_dataset.item_list:
        sample = current_train_dataset.sample_map[sample_id]
        sample["gt_score"] = float(sample["target_val"])
        sample["sample_type"] = "current"
        sample["is_replay"] = False
        sample["task_idx"] = int(cfg.cl_task_idx)

    replay_dataset = None
    if int(cfg.cl_task_idx) > 0:
        method = str(getattr(cfg, "cl_method", "")).strip().lower()
        if cfg.replay_sources:
            replay_sample_map = DatasetProcessor.build_replay_sample_map_from_eval(
                replay_sources=cfg.replay_sources,
                replay_total_len=cfg.replay_total_len,
                seed=cfg.seed,
                en_print=True,
            )
            if replay_sample_map:
                replay_dataset = Dataset(sample_map=replay_sample_map, split="train", cfg=ds_cfg, en_print=True)
                for sample_id in replay_dataset.item_list:
                    sample = replay_dataset.sample_map[sample_id]
                    sample["sample_type"] = "replay"
                    sample["is_replay"] = True
                    if sample.get("replay_score", None) is None and sample.get("target_val", None) is not None:
                        sample["replay_score"] = float(sample["target_val"])
        else:
            if method == "cs_lora" and bool(getattr(cfg, "enable_stage1_distill", True)):
                raise ValueError(
                    "cs_lora stage1 distillation requires offline replay predictions. "
                    "Please provide --replay_sources as `pred_json|source_json;...`."
                )
            print(f"[PREP] replay disabled or replay_sources empty for {method or 'current method'}")

    return current_train_dataset, replay_dataset


def _build_gate_dataset(
    cfg: RIQAConfig,
    current_train_dataset: Dataset,
    replay_dataset: Optional[Dataset],
):
    if replay_dataset is None or len(replay_dataset) <= 0:
        print("[PREP][gate] replay is empty, using full current-task dataset only")
        return current_train_dataset, None

    replay_task_sizes: Dict[int, int] = {}
    replay_task_names: Dict[int, str] = {}
    for sample_id in replay_dataset.item_list:
        sample = replay_dataset.sample_map[sample_id]
        task_idx = int(sample.get("task_idx", 0))
        replay_task_sizes[task_idx] = replay_task_sizes.get(task_idx, 0) + 1
        replay_task_names.setdefault(task_idx, str(sample.get("source_name", f"task_{task_idx}")))

    replay_task_count = len(replay_task_sizes)
    if replay_task_count <= 0:
        raise ValueError("Gate training requires replay samples with valid task_idx values.")

    target_replay_per_task = max(1, len(replay_dataset) // replay_task_count)

    gate_current_dataset = current_train_dataset
    if bool(getattr(cfg, "gate_balance_current_to_replay", True)):
        target_current_len = min(len(current_train_dataset), target_replay_per_task)
        if target_current_len < len(current_train_dataset):
            rng = random.Random(int(cfg.seed) + int(cfg.cl_task_idx) * 1009 + 17)
            sampled_indices = sorted(rng.sample(range(len(current_train_dataset)), k=target_current_len))
            gate_current_dataset = Subset(current_train_dataset, sampled_indices)
            print(
                f"[PREP][gate] sampled current-task data for per-task replay balance: "
                f"current_total={len(current_train_dataset)}, current_sampled={target_current_len}, "
                f"replay_total={len(replay_dataset)}, replay_tasks={replay_task_count}, "
                f"target_replay_per_task={target_replay_per_task}"
            )
        else:
            print(
                f"[PREP][gate] current-task data already <= per-task replay target: "
                f"current_total={len(current_train_dataset)}, replay_total={len(replay_dataset)}, "
                f"replay_tasks={replay_task_count}, target_replay_per_task={target_replay_per_task}"
            )
    else:
        print(
            f"[PREP][gate] current-task subsampling disabled: "
            f"current_total={len(current_train_dataset)}, replay_total={len(replay_dataset)}, "
            f"replay_tasks={replay_task_count}, target_replay_per_task={target_replay_per_task}"
        )
    replay_summaries = [
        f"{replay_task_names[task_idx]}(task={task_idx},n={replay_task_sizes[task_idx]})"
        for task_idx in sorted(replay_task_sizes.keys())
    ]
    print(
        "[PREP][gate] concatenated multi-dataset batches enabled: "
        f"gate_sources={_resolve_gate_training_sources(cfg)}, "
        f"current_batch={cfg.train_batch_size}, "
        f"replay_batch_per_task={cfg.train_batch_size}, "
        f"replay_tasks={len(replay_task_sizes)}, "
        f"steps_per_epoch={_num_batches_for_size(len(gate_current_dataset), cfg.train_batch_size, drop_last=False)}, "
        f"replay_sources=[{', '.join(replay_summaries)}]"
    )

    return gate_current_dataset, replay_dataset

def _run_gate_training_sources(
    *,
    model: RIQA,
    cfg: RIQAConfig,
    dataset,
    collator,
    auxiliary_replay_dataset: Optional[Dataset],
) -> None:
    gate_sources = _resolve_gate_training_sources(cfg)
    backbone = model.backbone
    for gate_source in gate_sources:
        print(f"[GATE] training gate source={gate_source}")
        cfg._active_gate_train_source = gate_source
        if hasattr(backbone, "set_active_gate_source"):
            backbone.set_active_gate_source(gate_source)
        _run_trainer_stage(
            model=model,
            cfg=cfg,
            dataset=dataset,
            collator=collator,
            stage_name="gate",
            auxiliary_replay_dataset=auxiliary_replay_dataset,
        )
        _save_gate_only_checkpoint(model=model, output_dir=cfg.output, gate_source=gate_source)
    if hasattr(cfg, "_active_gate_train_source"):
        delattr(cfg, "_active_gate_train_source")


def _make_image_gate_loader(dataset, cfg: RIQAConfig, seed_offset: int, batch_size: Optional[int] = None) -> DataLoader:
    batch_sampler = CyclingBatchSampler(
        dataset=dataset,
        batch_size=int(batch_size if batch_size is not None else cfg.train_batch_size),
        seed=int(cfg.seed) + int(seed_offset),
        drop_last=False,
    )
    dataloader_kwargs = {
        "dataset": dataset,
        "batch_sampler": batch_sampler,
        "collate_fn": _image_gate_collate,
        "num_workers": cfg.train_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if cfg.train_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
    return DataLoader(**dataloader_kwargs)


def _build_image_gate_training_batch(
    current_batch: Dict[str, object],
    replay_iters: Dict[str, object],
    replay_loaders: Dict[str, DataLoader],
) -> Dict[str, object]:
    images = list(current_batch["images"])
    labels = [current_batch["task_idx"]]
    for loader_key in sorted(replay_loaders.keys()):
        iterator = replay_iters.get(loader_key)
        if iterator is None:
            iterator = iter(replay_loaders[loader_key])
            replay_iters[loader_key] = iterator
        try:
            replay_batch = next(iterator)
        except StopIteration:
            iterator = iter(replay_loaders[loader_key])
            replay_iters[loader_key] = iterator
            replay_batch = next(iterator)
        images.extend(list(replay_batch["images"]))
        labels.append(replay_batch["task_idx"])
    return {"images": images, "task_idx": torch.cat(labels, dim=0)}


def _run_image_gate_training_source(
    *,
    cfg: RIQAConfig,
    dataset,
    auxiliary_replay_dataset: Optional[Dataset],
    gate_source: str,
) -> None:
    gate_source = str(gate_source).strip().lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = int(getattr(cfg, "cl_task_idx", 0)) + 1
    gate_model = ImageGateClassifier(source_name=gate_source, num_classes=num_classes)
    gate_model.to(device)
    gate_model.train()
    for param in gate_model.encoder.parameters():
        param.requires_grad = False

    current_loader = _make_image_gate_loader(dataset, cfg=cfg, seed_offset=4000)
    replay_loaders: Dict[str, DataLoader] = {}
    if auxiliary_replay_dataset is not None and len(auxiliary_replay_dataset) > 0:
        task_to_indices = _group_dataset_indices_by_task(auxiliary_replay_dataset)
        for order_idx, task_idx in enumerate(sorted(task_to_indices.keys())):
            subset = _build_source_subset(auxiliary_replay_dataset, task_to_indices[task_idx])
            replay_loaders[f"replay_task_{task_idx}"] = _make_image_gate_loader(
                subset,
                cfg=cfg,
                seed_offset=5000 + order_idx,
            )

    optimizer = torch.optim.AdamW(gate_model.gate_mlp.parameters(), lr=float(cfg.gate_lr), weight_decay=0.01)
    epochs = _stage_epochs(cfg, "gate")
    print(
        f"[GATE][image-only] source={gate_source}, epochs={epochs}, lr={cfg.gate_lr}, "
        f"current_batches={len(current_loader)}, replay_tasks={len(replay_loaders)}"
    )
    for epoch in range(epochs):
        replay_iters: Dict[str, object] = {}
        total_loss = 0.0
        total_steps = 0
        for current_batch in current_loader:
            train_batch = _build_image_gate_training_batch(
                current_batch=current_batch,
                replay_iters=replay_iters,
                replay_loaders=replay_loaders,
            )
            labels = train_batch["task_idx"].to(device=device, dtype=torch.long)
            outputs = gate_model(train_batch["images"], device=device)
            loss = F.cross_entropy(outputs["gate_logits"], labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            total_steps += 1
        mean_loss = total_loss / max(1, total_steps)
        print(f"[GATE][image-only] source={gate_source}, epoch={epoch + 1}/{epochs}, loss={mean_loss:.6f}")

    _save_image_gate_checkpoint(
        gate_model=gate_model,
        output_dir=cfg.output,
        gate_source=gate_source,
    )


def _run_image_gate_training_sources(
    *,
    cfg: RIQAConfig,
    dataset,
    auxiliary_replay_dataset: Optional[Dataset],
    gate_sources: List[str],
) -> None:
    for gate_source in gate_sources:
        _run_image_gate_training_source(
            cfg=cfg,
            dataset=dataset,
            auxiliary_replay_dataset=auxiliary_replay_dataset,
            gate_source=gate_source,
        )


def _run_shared_specific_training(
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    model: RIQA,
    collator,
    current_train_dataset: Dataset,
) -> None:
    _configure_runtime_training_features(model=model, cfg=cfg)

    current_train_dataset, replay_dataset = _prepare_shared_specific_datasets(
        cfg=cfg,
        ds_cfg=ds_cfg,
        current_train_dataset=current_train_dataset,
    )
    _save_replay_buffer_json(replay_dataset=replay_dataset, output_dir=cfg.output)

    current_task_idx = int(cfg.cl_task_idx)
    stage1_replay_active = (
        replay_dataset is not None
        and len(replay_dataset) > 0
        and bool(getattr(cfg, "enable_stage1_distill", True))
    )

    if stage1_replay_active:
        replay_task_sizes: Dict[int, int] = {}
        replay_task_names: Dict[int, str] = {}
        assert replay_dataset is not None
        for sample_id in replay_dataset.item_list:
            sample = replay_dataset.sample_map[sample_id]
            task_idx = int(sample.get("task_idx", 0))
            replay_task_sizes[task_idx] = replay_task_sizes.get(task_idx, 0) + 1
            replay_task_names.setdefault(task_idx, str(sample.get("source_name", f"task_{task_idx}")))
        replay_summaries = [
            f"{replay_task_names[task_idx]}(task={task_idx},n={replay_task_sizes[task_idx]})"
            for task_idx in sorted(replay_task_sizes.keys())
        ]
        replay_forward_copies = int(bool(getattr(cfg, "enable_stage1_distill", True)))
        effective_stage1_batch = cfg.train_batch_size + (
            len(replay_task_sizes) * cfg.stage1_replay_batch_size * replay_forward_copies
        )
        print(
            "[PREP][stage1] separate-forward replay enabled: "
            f"current_batch={cfg.train_batch_size}, "
            f"replay_batch_per_task={cfg.stage1_replay_batch_size}, "
            f"replay_tasks={len(replay_task_sizes)}, "
            f"replay_copies_per_task={replay_forward_copies}, "
            f"effective_batch={effective_stage1_batch}, "
            f"steps_per_epoch={_num_batches_for_size(len(current_train_dataset), cfg.train_batch_size, drop_last=False)}, "
            f"replay_sources=[{', '.join(replay_summaries)}]"
        )
    else:
        print(
            "[PREP][stage1] replay empty, using current-task batches only: "
            f"current_batch={cfg.train_batch_size}, "
            f"steps_per_epoch={_num_batches_for_size(len(current_train_dataset), cfg.train_batch_size, drop_last=False)}"
        )

    backbone = model.backbone
    if not hasattr(backbone, "set_shared_trainable"):
        raise TypeError("Current backbone does not support shared-specific staged training")
    backbone.set_shared_trainable(False)
    backbone.set_all_specific_trainable(False)
    backbone.set_gate_trainable(False)
    model.set_regression_head_trainable(True)
    backbone.set_shared_trainable(True)
    backbone.set_route_shared_only()
    _run_trainer_stage(
        model=model,
        cfg=cfg,
        dataset=current_train_dataset,
        collator=collator,
        stage_name="stage1",
        auxiliary_replay_dataset=replay_dataset if stage1_replay_active else None,
    )

    if bool(getattr(cfg, "enable_stage2_specific", True)):
        backbone.set_shared_trainable(False)
        backbone.set_all_specific_trainable(False)
        backbone.set_gate_trainable(False)
        model.set_regression_head_trainable(False)
        backbone.set_current_specific_trainable(True)
        backbone.set_route_task(current_task_idx)
        _run_trainer_stage(
            model=model,
            cfg=cfg,
            dataset=current_train_dataset,
            collator=collator,
            stage_name="stage2",
            route_task_idx=current_task_idx,
        )

    _save_model_checkpoint(model=model, output_dir=cfg.output)
    if (
        current_task_idx > 0
        and bool(getattr(cfg, "enable_gate_stage", True))
        and str(getattr(cfg, "cl_method", "")).strip().lower() == "cs_lora"
    ):
        gate_sources = _resolve_gate_training_sources(cfg)
        model_gate_sources = [source for source in gate_sources if not is_image_gate_source(source)]
        image_gate_sources = [source for source in gate_sources if is_image_gate_source(source)]
        gate_dataset, gate_replay_dataset = _build_gate_dataset(
            cfg=cfg,
            current_train_dataset=current_train_dataset,
            replay_dataset=replay_dataset,
        )
        if model_gate_sources:
            original_gate_feature_source = cfg.gate_feature_source
            cfg.gate_feature_source = ",".join(model_gate_sources)
            backbone.set_shared_trainable(False)
            backbone.set_all_specific_trainable(False)
            backbone.set_gate_trainable(False)
            model.set_regression_head_trainable(False)
            backbone.set_gate_trainable(True)
            backbone.set_route_no_lora()
            _run_gate_training_sources(
                model=model,
                cfg=cfg,
                dataset=gate_dataset,
                collator=collator,
                auxiliary_replay_dataset=gate_replay_dataset,
            )
            cfg.gate_feature_source = original_gate_feature_source
        if image_gate_sources:
            print("[GATE][image-only] releasing main model before image-source gate training")
            del model
            del backbone
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _run_image_gate_training_sources(
                cfg=cfg,
                dataset=gate_dataset,
                auxiliary_replay_dataset=gate_replay_dataset,
                gate_sources=image_gate_sources,
            )


def _run_shared_specific_lwf_training(
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    model: RIQA,
    collator,
    current_train_dataset: Dataset,
) -> None:
    current_task_idx = int(cfg.cl_task_idx)
    _configure_runtime_training_features(model=model, cfg=cfg)
    for sample_id in current_train_dataset.item_list:
        sample = current_train_dataset.sample_map[sample_id]
        sample["gt_score"] = float(sample["target_val"])
        sample["sample_type"] = "current"
        sample["is_replay"] = False
        sample["task_idx"] = int(cfg.cl_task_idx)

    offline_current_task_distill_targets = _load_current_task_distill_targets(
        getattr(cfg, "current_task_distill_sources", None),
        en_print=True,
    )
    teacher_model = None
    if current_task_idx > 0 and not offline_current_task_distill_targets:
        raise ValueError(
            "cs_lora_lwf requires offline current-task distillation targets when cl_task_idx > 0. "
            "Please provide --current_task_distill_sources."
        )
    print(
        "[PREP][cs_lora_lwf] stage1 uses current-task batches only: "
        f"current_batch={cfg.train_batch_size}, "
        f"steps_per_epoch={_num_batches_for_size(len(current_train_dataset), cfg.train_batch_size, drop_last=False)}"
    )

    backbone = model.backbone
    if not hasattr(backbone, "set_shared_trainable"):
        raise TypeError("Current backbone does not support shared-specific staged training")
    backbone.set_shared_trainable(False)
    backbone.set_all_specific_trainable(False)
    backbone.set_gate_trainable(False)
    model.set_regression_head_trainable(True)
    backbone.set_shared_trainable(True)
    backbone.set_route_shared_only()
    _run_trainer_stage(
        model=model,
        cfg=cfg,
        dataset=current_train_dataset,
        collator=collator,
        stage_name="stage1",
        lwf_teacher_model=teacher_model,
        offline_current_task_distill_targets=offline_current_task_distill_targets,
    )

    if bool(getattr(cfg, "enable_stage2_specific", True)):
        backbone.set_shared_trainable(False)
        backbone.set_all_specific_trainable(False)
        backbone.set_gate_trainable(False)
        model.set_regression_head_trainable(False)
        backbone.set_current_specific_trainable(True)
        backbone.set_route_task(current_task_idx)
        _run_trainer_stage(
            model=model,
            cfg=cfg,
            dataset=current_train_dataset,
            collator=collator,
            stage_name="stage2",
            route_task_idx=current_task_idx,
        )

    _save_model_checkpoint(model=model, output_dir=cfg.output)


def _run_cl_er_training(
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    model: RIQA,
    collator,
    current_train_dataset: Dataset,
) -> None:
    _configure_runtime_training_features(model=model, cfg=cfg)

    current_train_dataset, replay_dataset = _prepare_shared_specific_datasets(
        cfg=cfg,
        ds_cfg=ds_cfg,
        current_train_dataset=current_train_dataset,
    )
    _save_replay_buffer_json(replay_dataset=replay_dataset, output_dir=cfg.output)

    replay_active = replay_dataset is not None and len(replay_dataset) > 0
    if replay_active:
        replay_task_sizes: Dict[int, int] = {}
        replay_task_names: Dict[int, str] = {}
        assert replay_dataset is not None
        for sample_id in replay_dataset.item_list:
            sample = replay_dataset.sample_map[sample_id]
            task_idx = int(sample.get("task_idx", 0))
            replay_task_sizes[task_idx] = replay_task_sizes.get(task_idx, 0) + 1
            replay_task_names.setdefault(task_idx, str(sample.get("source_name", f"task_{task_idx}")))
        replay_summaries = [
            f"{replay_task_names[task_idx]}(task={task_idx},n={replay_task_sizes[task_idx]})"
            for task_idx in sorted(replay_task_sizes.keys())
        ]
        effective_batch = cfg.train_batch_size + (len(replay_task_sizes) * cfg.stage1_replay_batch_size)
        print(
            "[PREP][cl_er] separate-forward replay enabled: "
            f"current_batch={cfg.train_batch_size}, "
            f"replay_batch_per_task={cfg.stage1_replay_batch_size}, "
            f"replay_tasks={len(replay_task_sizes)}, "
            f"effective_batch={effective_batch}, "
            f"steps_per_epoch={_num_batches_for_size(len(current_train_dataset), cfg.train_batch_size, drop_last=False)}, "
            f"replay_sources=[{', '.join(replay_summaries)}]"
        )
    else:
        print(
            "[PREP][cl_er] replay empty, using current-task batches only: "
            f"current_batch={cfg.train_batch_size}, "
            f"steps_per_epoch={_num_batches_for_size(len(current_train_dataset), cfg.train_batch_size, drop_last=False)}"
        )

    model.set_regression_head_trainable(True)
    _run_trainer_stage(
        model=model,
        cfg=cfg,
        dataset=current_train_dataset,
        collator=collator,
        stage_name="stage1",
        auxiliary_replay_dataset=replay_dataset if replay_active else None,
    )
    _save_model_checkpoint(model=model, output_dir=cfg.output)


def _legacy_train(
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    model: RIQA,
    collator,
    current_train_dataset: Dataset,
) -> None:
    _configure_runtime_training_features(model=model, cfg=cfg)
    if getattr(cfg, "replay_sources", None):
        print(f"[WARN] Ignoring replay_sources for cl_method={cfg.cl_method}; legacy replay is disabled.")
    lwf_teacher_model = _build_lwf_teacher_model(cfg=cfg, model=model)

    if (
        str(getattr(cfg, "cl_method", "")).strip().lower() == "joint_learning"
        and isinstance(current_train_dataset, Dataset)
        and len(getattr(current_train_dataset, "indices_by_source", {})) > 1
    ):
        source_batch_counts = {
            source_idx: _num_batches_for_size(len(indices), cfg.train_batch_size, drop_last=False)
            for source_idx, indices in current_train_dataset.indices_by_source.items()
            if indices
        }
        primary_source_idx = max(source_batch_counts.items(), key=lambda item: (item[1], -item[0]))[0]
        source_summaries = [
            f"{current_train_dataset.source_names.get(source_idx, f'source_{source_idx}')}="
            f"{len(indices)} batches={source_batch_counts.get(source_idx, 0)}"
            for source_idx, indices in sorted(current_train_dataset.indices_by_source.items())
        ]
        effective_joint_batch = len(current_train_dataset.indices_by_source) * cfg.train_batch_size
        print(
            "Using joint-learning separate-forward multi-source steps: "
            f"sources={len(current_train_dataset.indices_by_source)}, "
            f"batch_per_source_step={cfg.train_batch_size}, "
            f"effective_batch={effective_joint_batch}, "
            f"steps_per_epoch={max(source_batch_counts.values()) if source_batch_counts else 1}, "
            f"primary_source={current_train_dataset.source_names.get(primary_source_idx, f'source_{primary_source_idx}')}, "
            f"source_sizes=[{', '.join(source_summaries)}]"
        )
    else:
        print("Legacy replay is disabled; using current-task dataset only")

    _run_trainer_stage(
        model=model,
        cfg=cfg,
        dataset=current_train_dataset,
        collator=collator,
        stage_name="legacy",
        lwf_teacher_model=lwf_teacher_model,
    )
    _save_model_checkpoint(model=model, output_dir=cfg.output)

def main():
    parser = HfArgumentParser((RIQAConfig, DatasetConfig))
    cfg, ds_cfg = parser.parse_args_into_dataclasses()
    if cfg.deterministic:
        enable_full_determinism(cfg.seed)
    else:
        set_seed(cfg.seed)

    # print("\nDATASET CONFIG:")
    # print("-=-=-=-=-=-=-=-=-=-=-=-")
    # print(json.dumps(asdict(ds_cfg), indent=2))

    ds_cfg.max_pixels = cfg.max_pixels
    ds_cfg.cl_task_idx = cfg.cl_task_idx

    backbone, processor = make_backbone(cfg)
    model = RIQA(cfg, backbone)
    if cfg.checkpoint is not None:
        print(f"Loading checkpoint from {cfg.checkpoint}...")
        load_checkpoint(cfg, model)

    collator = make_collator(cfg, processor)
    data_processor = DatasetProcessor(cfg=ds_cfg, en_print=True)
    current_train_dataset = data_processor.get_dataset(split="train", en_print=True)

    method = str(cfg.cl_method).strip().lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported cl_method={cfg.cl_method}. Expected one of: {sorted(SUPPORTED_METHODS)}")
    if method == "cs_lora":
        _run_shared_specific_training(
            cfg=cfg,
            ds_cfg=ds_cfg,
            model=model,
            collator=collator,
            current_train_dataset=current_train_dataset,
        )
        return
    if method == "cs_lora_lwf":
        _run_shared_specific_lwf_training(
            cfg=cfg,
            ds_cfg=ds_cfg,
            model=model,
            collator=collator,
            current_train_dataset=current_train_dataset,
        )
        return
    if method == "cl_er":
        _run_cl_er_training(
            cfg=cfg,
            ds_cfg=ds_cfg,
            model=model,
            collator=collator,
            current_train_dataset=current_train_dataset,
        )
        return
    _legacy_train(
        cfg=cfg,
        ds_cfg=ds_cfg,
        model=model,
        collator=collator,
        current_train_dataset=current_train_dataset,
    )


if __name__ == "__main__":
    main()
