import json
import os
from typing import Any, Dict, Optional

import torch
from pathlib import Path

from src.config import RIQAConfig


def init_padding_side(processor, cfg: RIQAConfig):
    def _get_padding_location():
        if hasattr(processor, "padding_side"):
            return processor
        if hasattr(processor, "tokenizer") and hasattr(processor.tokenizer, "padding_side"):
            return processor.tokenizer
        raise ValueError("Couldn't deduce padding_side from processor")

    pad_location = _get_padding_location()
    processor_padding = pad_location.padding_side

    def _log_padding_init(message: str):
        print(f"padding_side initialized {message}")

    if cfg.padding_side is None:
        cfg.padding_side = processor_padding
        _log_padding_init(f"from processor ({processor_padding})")
    else:
        if cfg.padding_side != processor_padding:
            pad_location.padding_side = cfg.padding_side
            _log_padding_init(f"from configuration ({cfg.padding_side}) different from processor ({processor_padding})")
        else:
            _log_padding_init(f"from configuration ({cfg.padding_side}) same as processor ({processor_padding})")


def resolve_runtime_device(cfg: RIQAConfig) -> torch.device:
    if torch.cuda.is_available():
        requested = str(getattr(cfg, "eval_device", "cuda")).strip()
        if requested.startswith("cuda"):
            return torch.device(requested)
        return torch.device("cuda")
    return torch.device("cpu")


def filter_model_inputs(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    ignored_keys = {"target_vals", "gt_scores", "replay_scores", "sample_types", "is_replay", "task_idx", "source_idx", "raw_batch"}
    return {
        key: value
        for key, value in batch.items()
        if key not in ignored_keys
    }


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def write_json_file(path: str | Path, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(path)


def save_eval_outputs(output_dir: str | Path, metrics: Dict[str, object], predictions: list[Dict[str, Any]]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = write_json_file(output_dir / "eval_test_metrics.json", metrics)
    preds_path = write_json_file(output_dir / "eval_test_predictions.json", predictions)
    print(f"Metrics saved to {metrics_path}")
    print(f"Predictions with targets saved to {preds_path}")


def save_checkpoint(trainer, output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model

    checkpoint_path = output_path / "adapter"
    backbone_state = model.backbone.export_continual_lora_state()
    checkpoint_payload = {
        "cl_task_idx": getattr(model.config, "cl_task_idx", 0),
        "backbone_state": backbone_state,
    }
    if not model.uses_task_heads():
        checkpoint_payload["regression_head"] = model.regression_head.state_dict()
    torch.save(checkpoint_payload, checkpoint_path)
    task_head_state = model.export_task_regression_heads_state()
    if task_head_state:
        torch.save(task_head_state, _regression_heads_path(str(output_path)))
    print(
        f"Saved continual-LoRA checkpoint to {checkpoint_path} "
        f"(stage={checkpoint_payload['cl_task_idx']})"
    )


def _checkpoint_path(checkpoint_dir: str) -> str:
    return os.path.join(checkpoint_dir, "adapter")


def _gate_checkpoint_path(checkpoint_dir: str, gate_source: str) -> str:
    return os.path.join(checkpoint_dir, f"gate__{str(gate_source).strip().lower()}")


def _regression_heads_path(checkpoint_dir: str) -> str:
    return os.path.join(checkpoint_dir, "regression_heads")


def read_checkpoint_payload(checkpoint_dir: str):
    checkpoint_path = _checkpoint_path(checkpoint_dir)
    assert os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
    return torch.load(checkpoint_path, map_location="cpu")


def read_gate_checkpoint_payload(checkpoint_dir: str, gate_source: str):
    checkpoint_path = _gate_checkpoint_path(checkpoint_dir, gate_source)
    assert os.path.exists(checkpoint_path), f"Gate checkpoint not found: {checkpoint_path}"
    return torch.load(checkpoint_path, map_location="cpu")


def load_checkpoint(eval_cfg: RIQAConfig, model):
    checkpoint_path = _checkpoint_path(eval_cfg.checkpoint)
    checkpoint_obj = read_checkpoint_payload(eval_cfg.checkpoint)

    checkpoint_stage = int(checkpoint_obj["cl_task_idx"])
    current_stage = int(getattr(eval_cfg, "cl_task_idx", 0))
    assert current_stage >= checkpoint_stage

    backbone_state = checkpoint_obj["backbone_state"]
    model.backbone.load_continual_lora_state(backbone_state)

    if model.uses_task_heads():
        regression_heads_path = _regression_heads_path(eval_cfg.checkpoint)
        model.load_task_regression_heads_state(torch.load(regression_heads_path, map_location="cpu"))
    else:
        model.regression_head.load_state_dict(checkpoint_obj["regression_head"])

    print(f"Loaded continual-LoRA checkpoint from: {checkpoint_path}")
    print(f"Checkpoint stage: {checkpoint_stage}")
    return model


def save_gate_checkpoint(trainer, output_dir: str, gate_source: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    gate_source = str(gate_source).strip().lower()
    checkpoint_path = output_path / f"gate__{gate_source}"
    gate_state = model.backbone.export_gate_state(gate_source)
    payload = {
        "gate_state": gate_state,
    }
    torch.save(payload, checkpoint_path)
    print(f"Saved gate checkpoint to {checkpoint_path} (source={gate_source})")


def load_gate_checkpoint(eval_cfg: RIQAConfig, model, gate_source: str, checkpoint_dir: Optional[str] = None):
    gate_dir = checkpoint_dir or getattr(eval_cfg, "gate_checkpoint", None) or getattr(eval_cfg, "checkpoint", None)
    if gate_dir is None:
        raise ValueError("No gate checkpoint directory was provided.")
    gate_source = str(gate_source).strip().lower()

    checkpoint_path = _gate_checkpoint_path(gate_dir, gate_source)
    gate_obj = read_gate_checkpoint_payload(gate_dir, gate_source)

    model.backbone.load_gate_state(gate_obj["gate_state"], source_name=gate_source)
    print(f"Loaded gate checkpoint from: {checkpoint_path}")
    print(f"Gate checkpoint source: {gate_source}")
    return model
