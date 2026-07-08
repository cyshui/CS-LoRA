from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


KG_JSON_DEFAULT_FILENAMES = (
    "kg_probs.json",
    "kg.json",
)
KG_ROUTE_DEFAULT_FILENAMES = {
    "kg": ("kg_probs.json", "kg.json"),
    "i_kg": ("i_kg_probs.json",),
    "d_kg": ("d_kg_probs.json",),
    "scnn_kg": ("scnn_kg_probs.json",),
    "qwen_eb_kg": ("qwen_eb_kg_probs.json",),
    "score_softmax": ("kg_probs.json", "kg.json"),
    "i_score_softmax": ("i_kg_probs.json",),
    "d_score_softmax": ("d_kg_probs.json",),
}
KG_WEIGHT_KEYS = (
    "weights",
    "probs",
    "probabilities",
    "kg_weights",
    "task_probs",
    "route_weights",
)
DEFAULT_KG_TASK_ORDER = ["koniq", "kadid", "pipal", "agiqa"]


def _normalize_lookup_path(path: str | os.PathLike[str]) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def resolve_kg_json_path(cfg, ds_cfg, eval_route: str = "kg") -> str:
    candidates: List[Path] = []
    configured = getattr(cfg, "kg_json", None)
    if configured:
        candidates.append(Path(str(configured)).expanduser())

    route = str(eval_route or "kg").strip().lower()
    default_filenames = KG_ROUTE_DEFAULT_FILENAMES.get(route, KG_JSON_DEFAULT_FILENAMES)
    for base_json in (getattr(ds_cfg, "test_json", None), getattr(ds_cfg, "train_json", None)):
        if not base_json:
            continue
        base_dir = Path(str(base_json)).expanduser().resolve().parent
        for filename in default_filenames:
            candidates.append(base_dir / filename)

    seen = set()
    for candidate in candidates:
        normalized = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        if candidate.is_file():
            return str(candidate.resolve())

    searched = ", ".join(str(path) for path in candidates) if candidates else "<none>"
    raise FileNotFoundError(
        "No KG probability JSON was found. "
        f"Pass --kg_json explicitly or place one of {default_filenames} beside the dataset json. "
        f"Searched: {searched}"
    )


def _extract_record_weights(record: Any) -> torch.Tensor:
    payload = record
    if isinstance(record, dict):
        payload = None
        for key in KG_WEIGHT_KEYS:
            if key in record:
                payload = record[key]
                break
        if payload is None:
            raise ValueError(
                f"KG record is missing probability payload. Expected one of keys={KG_WEIGHT_KEYS}."
            )

    if not isinstance(payload, list) or not payload:
        raise ValueError("KG probability payload must be a non-empty list.")

    try:
        weights = torch.tensor([float(value) for value in payload], dtype=torch.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid KG probability payload: {payload}") from exc

    if not torch.isfinite(weights).all():
        raise ValueError("KG probability payload contains NaN or Inf.")
    if torch.any(weights < -1e-6):
        raise ValueError(f"KG probability payload contains negative values: {payload}")

    weights = weights.clamp_min(0.0)
    total = float(weights.sum().item())
    if total <= 0.0:
        raise ValueError("KG probability payload sums to zero.")
    return weights / total


def _normalize_kg_record(record: Any, fallback_index: int) -> Dict[str, object]:
    normalized: Dict[str, object] = {
        "index": int(fallback_index),
        "image_path": None,
        "weights": _extract_record_weights(record),
    }
    if not isinstance(record, dict):
        return normalized

    if "index" in record and record["index"] is not None:
        normalized["index"] = int(record["index"])
    image_path = record.get("image_path")
    if image_path:
        normalized["image_path"] = _normalize_lookup_path(str(image_path))
    return normalized


def load_kg_probability_state(json_path: str | Path) -> Dict[str, object]:
    json_path = Path(json_path).expanduser().resolve()
    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    task_order = None
    records_payload = payload
    if isinstance(payload, dict):
        for key in ("records", "samples", "data"):
            if key in payload:
                records_payload = payload[key]
                break
        task_order = payload.get("task_order")

    if not isinstance(records_payload, list):
        raise ValueError(
            f"KG probability JSON must be a list or contain a list under records/samples/data: {json_path}"
        )

    normalized_records: List[Dict[str, object]] = []
    weights_by_index: Dict[int, torch.Tensor] = {}
    weights_by_image_path: Dict[str, torch.Tensor] = {}
    for fallback_index, record in enumerate(records_payload):
        normalized = _normalize_kg_record(record, fallback_index)
        record_index = int(normalized["index"])
        if record_index in weights_by_index:
            raise ValueError(f"Duplicate KG record index={record_index} in {json_path}")
        weights = normalized["weights"]
        assert isinstance(weights, torch.Tensor)
        weights_by_index[record_index] = weights
        image_path = normalized.get("image_path")
        if image_path is not None:
            weights_by_image_path[str(image_path)] = weights
        normalized_records.append(normalized)

    return {
        "path": str(json_path),
        "task_order": list(task_order) if isinstance(task_order, list) else None,
        "records": normalized_records,
        "weights_by_index": weights_by_index,
        "weights_by_image_path": weights_by_image_path,
    }


def _parse_task_order(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    names = [part.strip() for part in str(value).replace(";", ",").split(",") if part.strip()]
    return names or None


def _slice_and_normalize_weights(
    weights: torch.Tensor,
    expected_task_count: int,
    *,
    source_task_order: Optional[List[str]] = None,
    target_task_order: Optional[List[str]] = None,
) -> torch.Tensor:
    expected_task_count = int(expected_task_count)
    if weights.dim() != 1:
        raise ValueError(f"KG probability row must be 1D, got shape={tuple(weights.shape)}")
    if int(weights.shape[0]) < expected_task_count:
        raise ValueError(
            f"KG probability row length={int(weights.shape[0])} is smaller than expected_task_count={expected_task_count}"
        )

    if target_task_order:
        if source_task_order is None:
            if int(weights.shape[0]) <= len(DEFAULT_KG_TASK_ORDER):
                source_task_order = DEFAULT_KG_TASK_ORDER[: int(weights.shape[0])]
            else:
                source_task_order = DEFAULT_KG_TASK_ORDER + [
                    f"task_{idx}" for idx in range(len(DEFAULT_KG_TASK_ORDER), int(weights.shape[0]))
                ]
        if len(source_task_order) < expected_task_count:
            raise ValueError(
                f"KG source task order length={len(source_task_order)} is smaller than expected_task_count={expected_task_count}"
            )
        source_index = {str(name): idx for idx, name in enumerate(source_task_order)}
        resolved = torch.zeros(expected_task_count, dtype=torch.float32)
        for task_name in target_task_order:
            task_name = str(task_name)
            if task_name not in source_index:
                raise ValueError(f"KG target task `{task_name}` is missing from source task order={source_task_order}")
            task_idx = int(source_index[task_name])
            if task_idx >= expected_task_count:
                raise ValueError(
                    f"KG target task `{task_name}` maps to index={task_idx}, "
                    f"but expected_task_count={expected_task_count}"
                )
            resolved[task_idx] = weights[task_idx].to(dtype=torch.float32)
    else:
        resolved = weights[:expected_task_count].to(dtype=torch.float32).clone()

    total = float(resolved.sum().item())
    if total <= 0.0:
        raise ValueError("Sliced KG probability row sums to zero.")
    return resolved / total


def build_kg_class_weights_from_raw_batch(
    *,
    raw_batch,
    state: Dict[str, object],
    expected_task_count: int,
    device: torch.device,
    target_task_order: Optional[str] = None,
) -> torch.Tensor:
    if not isinstance(raw_batch, list) or not raw_batch:
        raise ValueError("KG evaluation requires a non-empty raw_batch with sample metadata.")

    weights_by_index = state.get("weights_by_index")
    weights_by_image_path = state.get("weights_by_image_path")
    if not isinstance(weights_by_index, dict) or not isinstance(weights_by_image_path, dict):
        raise ValueError("Invalid KG probability state.")

    rows: List[torch.Tensor] = []
    for row_idx, sample in enumerate(raw_batch):
        if not isinstance(sample, dict):
            raise ValueError(f"Invalid raw_batch sample at row_idx={row_idx}: expected dict, got {type(sample)}")

        resolved_weights: Optional[torch.Tensor] = None
        sample_index = sample.get("sample_index", None)
        image_path = sample.get("image_path", None)
        normalized_image_path = _normalize_lookup_path(image_path) if image_path else None

        if sample_index is not None:
            sample_index = int(sample_index)
            resolved_weights = weights_by_index.get(sample_index)
        if resolved_weights is None and normalized_image_path is not None:
            resolved_weights = weights_by_image_path.get(normalized_image_path)

        if resolved_weights is None:
            raise KeyError(
                "Failed to match sample to KG probability JSON. "
                f"row_idx={row_idx}, sample_index={sample_index}, image_path={image_path}"
            )

        rows.append(
            _slice_and_normalize_weights(
                resolved_weights,
                expected_task_count=expected_task_count,
                source_task_order=state.get("task_order"),
                target_task_order=_parse_task_order(target_task_order),
            )
        )

    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)
