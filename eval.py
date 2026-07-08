import json
import os
import sys
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import HfArgumentParser, enable_full_determinism, set_seed

from src.backbones import make_backbone
from src.collator import make_collator
from src.config import RIQAConfig
from src.dataset import DatasetConfig, DatasetProcessor
from src.kg import (
    build_kg_class_weights_from_raw_batch,
    load_kg_probability_state,
    resolve_kg_json_path,
)
from src.image_gate import is_image_gate_source
from src.model import RIQA
from src.utils import (
    filter_model_inputs,
    load_gate_checkpoint,
    load_checkpoint,
    move_batch_to_device,
    resolve_runtime_device,
    save_eval_outputs,
)

DEFAULT_TASK_ORDER = ["koniq", "kadid", "pipal", "agiqa"]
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
KG_EVAL_ROUTE_ORDER = ("kg", "i_kg", "d_kg", "scnn_kg", "qwen_eb_kg")
KG_EVAL_ROUTES = set(KG_EVAL_ROUTE_ORDER)
IMAGE_EMBEDDING_KG_EVAL_ROUTE_ORDER = ("scnn_kg", "qwen_eb_kg")
AGGREGATE_EVAL_ROUTE_ORDER = ("average", "sum")
AGGREGATE_EVAL_ROUTES = set(AGGREGATE_EVAL_ROUTE_ORDER)
SCORE_SOFTMAX_EVAL_ROUTE_ORDER = ("score_softmax", "i_score_softmax", "d_score_softmax")
SCORE_SOFTMAX_EVAL_ROUTES = set(SCORE_SOFTMAX_EVAL_ROUTE_ORDER)
SCORE_SOFTMAX_KG_ROUTE = {
    "score_softmax": "kg",
    "i_score_softmax": "i_kg",
    "d_score_softmax": "d_kg",
}


def _has_order_token(value: object) -> bool:
    if value is None:
        return False
    parts = [part for part in str(value).strip().lower().split("_") if part]
    return any(part.startswith("order") and part[5:].isdigit() for part in parts)


def _is_ordered_experiment(cfg: RIQAConfig, output_dir: Optional[str] = None) -> bool:
    candidates = [
        output_dir,
        getattr(cfg, "output", None),
        getattr(cfg, "checkpoint", None),
        getattr(cfg, "gate_checkpoint", None),
    ]
    return any(_has_order_token(candidate) for candidate in candidates)


def _is_eval_output_complete(output_dir: str | os.PathLike[str]) -> bool:
    output_path = os.path.abspath(os.fspath(output_dir))
    return (
        os.path.isfile(os.path.join(output_path, "eval_test_metrics.json"))
        and os.path.isfile(os.path.join(output_path, "eval_test_predictions.json"))
    )


def _load_existing_eval_outputs(output_dir: str | os.PathLike[str]) -> Tuple[Dict[str, object], List[Dict]]:
    output_path = os.path.abspath(os.fspath(output_dir))
    metrics_path = os.path.join(output_path, "eval_test_metrics.json")
    predictions_path = os.path.join(output_path, "eval_test_predictions.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(predictions_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)
    return metrics, predictions


def _resolve_gate_eval_source(cfg: RIQAConfig, backbone) -> str:
    configured = str(getattr(cfg, "gate_eval_source", "no_lora")).strip().lower()
    if configured not in {"no_lora", "shared_only", "qwen3_vl_embedding_2b", "scnn"}:
        raise ValueError(
            f"Unsupported gate_eval_source={configured}. Expected no_lora|shared_only|qwen3_vl_embedding_2b|scnn"
        )
    available = list(backbone.get_gate_source_names()) if hasattr(backbone, "get_gate_source_names") else ["no_lora"]
    if configured not in available:
        raise ValueError(
            f"Requested gate_eval_source={configured}, but available gate sources are {available}"
        )
    return configured

def _safe_corr_pair(targets: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    pearson = float(pearsonr(targets, scores)[0])
    spearman = float(spearmanr(targets, scores)[0])
    return pearson, spearman


def _uses_kg_eval(method: str) -> bool:
    return str(method).strip().lower() in {
        "cl_singlemr_kg",
        "cl_singlemr_lwf_kg",
        "cl_mutimr_kg",
    }


def _load_kg_state_for_eval(cfg: RIQAConfig, ds_cfg: DatasetConfig, eval_route: str = "kg") -> Dict[str, object]:
    kg_json_path = resolve_kg_json_path(cfg, ds_cfg, eval_route=eval_route)
    return load_kg_probability_state(kg_json_path)


def _score_softmax_kg_route(eval_route: str, method: str) -> Optional[str]:
    route = str(eval_route).strip().lower()
    if route not in SCORE_SOFTMAX_EVAL_ROUTES:
        return None
    if route == "score_softmax" and str(method).strip().lower() != "cs_lora_lwf":
        return None
    return SCORE_SOFTMAX_KG_ROUTE[route]


def _compute_batch_kg_weights(
    *,
    raw_batch,
    kg_state: Dict[str, object],
    cfg: RIQAConfig,
    device: torch.device,
) -> torch.Tensor:
    return build_kg_class_weights_from_raw_batch(
        raw_batch=raw_batch,
        state=kg_state,
        expected_task_count=int(getattr(cfg, "cl_task_idx", 0)) + 1,
        device=device,
        target_task_order=getattr(cfg, "kg_target_task_order", None),
    )


def _resolve_shared_specific_eval_route(cfg: RIQAConfig) -> Dict[str, object]:
    eval_route = str(getattr(cfg, "eval_route", "softmax")).strip().lower()

    if eval_route not in {
        "shared_only",
        "oracle",
        "top1",
        "softmax",
        "momentum_softmax",
        "kg",
        "i_kg",
        "d_kg",
        "scnn_kg",
        "qwen_eb_kg",
        *AGGREGATE_EVAL_ROUTES,
        *SCORE_SOFTMAX_EVAL_ROUTES,
    }:
        raise ValueError(
            f"Unsupported eval_route={eval_route}. Expected oracle|shared_only|top1|softmax|momentum_softmax|kg|i_kg|d_kg|scnn_kg|qwen_eb_kg|average|sum|score_softmax|i_score_softmax|d_score_softmax"
        )

    route_info: Dict[str, object] = {"eval_route": eval_route}
    if eval_route == "oracle":
        oracle_task_idx = getattr(cfg, "oracle_task_idx", None)
        if oracle_task_idx is None:
            raise ValueError("eval_route=oracle requires --oracle_task_idx")
        route_info["oracle_task_idx"] = int(oracle_task_idx)
    elif eval_route == "momentum_softmax":
        route_info["momentum_beta"] = float(getattr(cfg, "momentum_softmax_beta", 0.9))
    return route_info

def _collect_shared_specific_gate_cache(
    *,
    model: RIQA,
    dataloader: DataLoader,
    gate_source: str,
    device: str | torch.device,
) -> List[Dict[str, object]]:
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    batches: List[Dict[str, object]] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Caching gate logits"):
            model_inputs = move_batch_to_device(batch, device)
            if is_image_gate_source(gate_source) and hasattr(model.backbone, "compute_image_gate_outputs"):
                gate_logits, gate_values = model.backbone.compute_image_gate_outputs(
                    model_inputs.get("raw_batch", None),
                    gate_source,
                )
            else:
                model.backbone.set_gate_image_batch(model_inputs.get("raw_batch", None))
                filtered_inputs = filter_model_inputs(model_inputs)
                model.backbone.set_active_gate_source(gate_source)
                if gate_source == "no_lora":
                    model.backbone.set_route_no_lora()
                elif gate_source == "shared_only":
                    model.backbone.set_route_shared_only()
                elif gate_source in {"qwen3_vl_embedding_2b", "scnn"}:
                    model.backbone.set_route_no_lora()
                else:
                    raise ValueError(f"Unsupported gate source `{gate_source}`")
                gate_outputs = model(**filtered_inputs)
                gate_logits = gate_outputs.get("gate_logits", None)
                gate_values = gate_outputs.get("gate_vals", None)
            batch_payload: Dict[str, object] = {}
            task_idx = model_inputs.get("task_idx", None)
            batch_payload["gate_logits"] = gate_logits.float().detach().cpu() if gate_logits is not None else None
            batch_payload["gate_values"] = gate_values.float().detach().cpu() if gate_values is not None else None
            batch_payload["task_idx"] = task_idx.detach().cpu() if task_idx is not None else None
            batches.append(batch_payload)
    if hasattr(model.backbone, "set_gate_output_enabled"):
        model.backbone.set_gate_output_enabled(True)
    model.backbone.set_route_shared_only()
    return batches


def _gate_cache_tensor_to_rows(tensor: Optional[torch.Tensor]) -> Optional[List[object]]:
    if tensor is None:
        return None
    values = tensor.detach().cpu().tolist()
    if tensor.dim() <= 1:
        return [values]
    return values


def _gate_cache_task_idx_to_rows(task_idx: Optional[torch.Tensor], num_rows: int) -> List[Optional[int]]:
    if task_idx is None:
        return [None] * int(num_rows)
    flat_task_idx = task_idx.detach().cpu().reshape(-1).tolist()
    if len(flat_task_idx) != int(num_rows):
        raise ValueError(
            f"Gate cache task_idx length mismatch: num_rows={num_rows}, task_idx_len={len(flat_task_idx)}"
        )
    return [int(v) for v in flat_task_idx]


def _save_shared_specific_gate_cache_jsonl(
    cache_path: str,
    cache_meta: Dict[str, object],
    batches: List[Dict[str, object]],
) -> None:
    meta_path = f"{cache_path}.meta.json"
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for batch_idx, batch_payload in enumerate(batches):
            gate_logits = batch_payload.get("gate_logits")
            gate_values = batch_payload.get("gate_values")
            task_idx = batch_payload.get("task_idx")

            num_rows = 0
            if gate_logits is not None:
                num_rows = int(gate_logits.shape[0]) if gate_logits.dim() > 1 else 1
            elif gate_values is not None:
                num_rows = int(gate_values.shape[0]) if gate_values.dim() > 1 else 1
            elif task_idx is not None:
                num_rows = int(task_idx.reshape(-1).shape[0])

            if num_rows <= 0:
                continue

            gate_logits_rows = _gate_cache_tensor_to_rows(gate_logits)
            gate_values_rows = _gate_cache_tensor_to_rows(gate_values)
            task_idx_rows = _gate_cache_task_idx_to_rows(task_idx, num_rows)
            for row_idx in range(num_rows):
                record = {
                    "batch_idx": int(batch_idx),
                    "row_idx": int(row_idx),
                    "gate_logits": None if gate_logits_rows is None else gate_logits_rows[row_idx],
                    "gate_values": None if gate_values_rows is None else gate_values_rows[row_idx],
                    "task_idx": task_idx_rows[row_idx],
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(cache_meta, f, ensure_ascii=True, indent=2)


def _read_shared_specific_gate_cache_jsonl(cache_path: str) -> Optional[List[Dict[str, object]]]:
    if not os.path.isfile(cache_path):
        return None

    grouped_rows: Dict[int, List[Dict[str, object]]] = {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                batch_idx = int(row["batch_idx"])
                grouped_rows.setdefault(batch_idx, []).append(row)
    except Exception as exc:
        print(f"[CACHE] Failed to load gate cache from {cache_path}: {exc}")
        return None

    if not grouped_rows:
        print(f"[CACHE] Gate cache is empty, ignoring: {cache_path}")
        return None

    batches: List[Dict[str, object]] = []
    expected_batch_indices = list(range(len(grouped_rows)))
    actual_batch_indices = sorted(grouped_rows.keys())
    if actual_batch_indices != expected_batch_indices:
        print(
            f"[CACHE] Gate cache batch indices are not contiguous, ignoring stale cache: {cache_path}"
        )
        return None

    for batch_idx in actual_batch_indices:
        rows = sorted(grouped_rows[batch_idx], key=lambda item: int(item.get("row_idx", 0)))
        gate_logits_rows = [row.get("gate_logits") for row in rows]
        gate_values_rows = [row.get("gate_values") for row in rows]
        task_idx_rows = [row.get("task_idx") for row in rows]

        batch_payload: Dict[str, object] = {
            "gate_logits": None,
            "gate_values": None,
            "task_idx": None,
        }
        if any(row is not None for row in gate_logits_rows):
            if not all(row is not None for row in gate_logits_rows):
                print(f"[CACHE] Mixed null gate_logits rows in batch {batch_idx}, ignoring: {cache_path}")
                return None
            batch_payload["gate_logits"] = torch.tensor(gate_logits_rows, dtype=torch.float32)
        if any(row is not None for row in gate_values_rows):
            if not all(row is not None for row in gate_values_rows):
                print(f"[CACHE] Mixed null gate_values rows in batch {batch_idx}, ignoring: {cache_path}")
                return None
            batch_payload["gate_values"] = torch.tensor(gate_values_rows, dtype=torch.float32)
        if any(row is not None for row in task_idx_rows):
            if not all(row is not None for row in task_idx_rows):
                print(f"[CACHE] Mixed null task_idx rows in batch {batch_idx}, ignoring: {cache_path}")
                return None
            batch_payload["task_idx"] = torch.tensor(task_idx_rows, dtype=torch.long)
        batches.append(batch_payload)

    print(f"[CACHE] Loaded gate cache from {cache_path}")
    return batches


def _load_shared_specific_gate_cache_jsonl(
    cache_path: str,
    cache_meta: Dict[str, object],
) -> Optional[List[Dict[str, object]]]:
    meta_path = f"{cache_path}.meta.json"
    if not os.path.isfile(cache_path):
        return None

    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)
        except Exception as exc:
            print(f"[CACHE] Failed to load gate cache meta from {meta_path}: {exc}")
            loaded_meta = None

        if loaded_meta == cache_meta:
            return _read_shared_specific_gate_cache_jsonl(cache_path)

        if loaded_meta is not None:
            print(f"[CACHE] Gate cache meta mismatch, reusing existing cache file: {cache_path}")
        else:
            print(f"[CACHE] Gate cache meta unreadable, reusing existing cache file: {cache_path}")
    else:
        print(f"[CACHE] Gate cache meta missing, reusing existing cache file: {cache_path}")

    return _read_shared_specific_gate_cache_jsonl(cache_path)


def _load_or_build_shared_specific_gate_cache(
    *,
    model: RIQA,
    dataloader: DataLoader,
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    output_dir: str,
    device: str | torch.device,
) -> List[Dict[str, object]]:
    gate_source = _resolve_gate_eval_source(cfg, model.backbone)
    cache_path = _resolve_shared_specific_gate_cache_path(
        output_dir=output_dir,
        ds_cfg=ds_cfg,
        gate_source=gate_source,
    )
    cache_meta = {
        "checkpoint": os.path.abspath(cfg.checkpoint) if cfg.checkpoint else None,
        "gate_checkpoint": os.path.abspath(cfg.gate_checkpoint) if cfg.gate_checkpoint else None,
        "test_json": os.path.abspath(ds_cfg.test_json) if ds_cfg.test_json else None,
        "cl_task_idx": int(getattr(cfg, "cl_task_idx", 0)),
        "test_batch_size": int(getattr(cfg, "test_batch_size", 0)),
        "gate_source": gate_source,
    }
    batches = _load_shared_specific_gate_cache_jsonl(cache_path, cache_meta)
    if batches is not None:
        return batches

    batches = _collect_shared_specific_gate_cache(
        model=model,
        dataloader=dataloader,
        gate_source=gate_source,
        device=device,
    )
    _save_shared_specific_gate_cache_jsonl(cache_path, cache_meta, batches)
    print(f"[CACHE] Saved gate cache to {cache_path}")
    return batches


def _resolve_shared_specific_gate_cache_path(
    *,
    output_dir: str,
    ds_cfg: DatasetConfig,
    gate_source: str,
) -> str:
    base_dir = os.path.dirname(os.path.abspath(output_dir))
    test_json = getattr(ds_cfg, "test_json", None)
    dataset_name = None
    split_name = None
    if test_json:
        try:
            test_json_path = os.path.abspath(test_json)
            dataset_name = os.path.basename(os.path.dirname(test_json_path)).strip()
            split_name = os.path.splitext(os.path.basename(test_json_path))[0].strip()
        except Exception:
            dataset_name = None
            split_name = None

    output_name = os.path.basename(os.path.abspath(output_dir)).strip()
    if not dataset_name:
        dataset_name = output_name or "eval"
    if split_name and split_name != "test":
        cache_base_name = f"{dataset_name}_{split_name}"
    else:
        cache_base_name = dataset_name
    return os.path.join(base_dir, f"{cache_base_name}__gate_cache__{str(gate_source).strip().lower()}.jsonl")


def _is_eval_route_explicitly_set(argv: Optional[List[str]] = None) -> bool:
    args = sys.argv[1:] if argv is None else list(argv)
    return any(arg == "--eval_route" or arg.startswith("--eval_route=") for arg in args)


def _should_auto_run_gated_bundle(
    *,
    method: str,
    cl_task_idx: int,
    eval_route_explicit: bool,
) -> bool:
    return method in {"cs_lora", "cs_lora_lwf"} and not eval_route_explicit and int(cl_task_idx) >= 0


def _should_include_kg_in_gated_eval_bundle(
    method: str,
    gate_eval_source: str,
    *,
    ordered_experiment: bool = False,
) -> bool:
    if ordered_experiment:
        return False
    normalized_method = str(method).strip().lower()
    normalized_source = str(gate_eval_source).strip().lower()
    if normalized_method == "cs_lora" and normalized_source in {"scnn", "qwen3_vl_embedding_2b"}:
        return False
    return True


def _kg_eval_routes_for_gated_bundle(
    method: str,
    gate_eval_source: str,
    *,
    ordered_experiment: bool = False,
) -> Tuple[str, ...]:
    if ordered_experiment:
        return ()
    if _should_include_kg_in_gated_eval_bundle(
        method,
        gate_eval_source,
        ordered_experiment=False,
    ):
        return KG_EVAL_ROUTE_ORDER
    return IMAGE_EMBEDDING_KG_EVAL_ROUTE_ORDER


def _compute_gate_stats_from_cache(gate_cache_batches: List[Dict[str, object]]) -> Dict[str, object]:
    gate_correct = 0
    gate_total = 0
    confusion: Dict[int, Dict[int, int]] = {}
    for batch_payload in gate_cache_batches:
        gate_logits = batch_payload.get("gate_logits")
        task_idx = batch_payload.get("task_idx")
        if gate_logits is None or task_idx is None:
            continue
        pred_task = torch.argmax(gate_logits, dim=-1).reshape(-1).cpu()
        task_cpu = task_idx.reshape(-1).cpu()
        gate_correct += int((pred_task == task_cpu).sum().item())
        gate_total += int(task_cpu.numel())
        for gold, pred in zip(task_cpu.tolist(), pred_task.tolist()):
            confusion.setdefault(int(gold), {})
            confusion[int(gold)][int(pred)] = confusion[int(gold)].get(int(pred), 0) + 1

    if gate_total <= 0:
        return {}
    return {
        "gate_acc": float(gate_correct / float(gate_total)),
        "gate_confusion": confusion,
    }


def evaluate_model(model, dataloader, device="cuda"):
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    all_preds = []
    all_target_vals = []
    records: List[Dict] = []
    gate_correct = 0
    gate_total = 0
    confusion: Dict[int, Dict[int, int]] = {}
    sample_index = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            model_inputs = move_batch_to_device(batch, device)
            target_vals = model_inputs.pop("target_vals")
            task_idx = model_inputs.get("task_idx", None)

            outputs = model(**filter_model_inputs(model_inputs))

            preds = outputs["logits"].float().cpu().numpy().reshape(-1)
            gate_vals = outputs.get("gate_vals", None)
            gate_logits = outputs.get("gate_logits", None)
            if gate_vals is not None:
                gate_vals = gate_vals.float().cpu().numpy()
            if gate_logits is not None:
                gate_logits = gate_logits.float().cpu()
            target_vals = target_vals.float().cpu().numpy().reshape(-1)
            all_preds.extend(preds)
            all_target_vals.extend(target_vals)

            if gate_logits is not None and task_idx is not None:
                task_cpu = task_idx.detach().cpu().reshape(-1)
                pred_task = torch.argmax(gate_logits, dim=-1).reshape(-1).cpu()
                gate_correct += int((pred_task == task_cpu).sum().item())
                gate_total += int(task_cpu.numel())
                for gold, pred in zip(task_cpu.tolist(), pred_task.tolist()):
                    confusion.setdefault(int(gold), {})
                    confusion[int(gold)][int(pred)] = confusion[int(gold)].get(int(pred), 0) + 1

            for row_idx, (pred, target) in enumerate(zip(preds.tolist(), target_vals.tolist())):
                record = {
                    "index": sample_index,
                    "pred": float(pred),
                    "target": float(target),
                }
                if gate_vals is not None:
                    gate_row = [float(x) for x in gate_vals[row_idx].tolist()]
                    record["gate_softmax"] = gate_row
                    record["gate_selected_index"] = int(np.argmax(gate_row))
                if gate_logits is not None:
                    record["gate_logits"] = [float(x) for x in gate_logits[row_idx].tolist()]
                records.append(record)
                sample_index += 1

    all_preds = np.asarray(all_preds, dtype=np.float64)
    all_target_vals = np.asarray(all_target_vals, dtype=np.float64)

    pearson, spearman = _safe_corr_pair(all_target_vals, all_preds)

    metrics = {
        "pearson": pearson,
        "spearman": spearman,
        "num_samples": len(all_target_vals),
        "score_source": "raw_pred",
    }
    if gate_total > 0:
        metrics["gate_acc"] = float(gate_correct / float(gate_total))
        metrics["gate_confusion"] = confusion

    return metrics, records


def evaluate_kg_method(
    model: RIQA,
    dataloader: DataLoader,
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    device="cuda",
):
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    device_obj = device if isinstance(device, torch.device) else torch.device(device)

    eval_route = str(getattr(cfg, "eval_route", "kg")).strip().lower()
    if eval_route not in KG_EVAL_ROUTES.union(AGGREGATE_EVAL_ROUTES):
        eval_route = "kg"
    kg_state = None
    kg_json_path = ""
    if eval_route in KG_EVAL_ROUTES:
        kg_state = _load_kg_state_for_eval(cfg, ds_cfg, eval_route=eval_route)
        kg_json_path = str(kg_state.get("path", ""))
    method = str(getattr(cfg, "cl_method", "")).strip().lower()
    current_task_idx = int(getattr(cfg, "cl_task_idx", 0))

    all_preds: List[float] = []
    all_target_vals: List[float] = []
    records: List[Dict] = []
    sample_index = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating KG"):
            model_inputs = move_batch_to_device(batch, device)
            raw_batch = model_inputs.get("raw_batch", None)
            target_vals = model_inputs.pop("target_vals")
            filtered_inputs = filter_model_inputs(model_inputs)
            if eval_route in AGGREGATE_EVAL_ROUTES:
                class_weights = _build_aggregate_route_class_weights(
                    batch_size=int(target_vals.shape[0]),
                    num_classes=current_task_idx + 1,
                    route=eval_route,
                    device=device_obj,
                )
            else:
                assert kg_state is not None
                class_weights = _compute_batch_kg_weights(
                    raw_batch=raw_batch,
                    kg_state=kg_state,
                    cfg=cfg,
                    device=device,
                )

            if method in {"cl_singlemr_kg", "cl_singlemr_lwf_kg"}:
                if hasattr(model.backbone, "set_route_task"):
                    model.backbone.set_route_task(0)
                model.set_head_route_external_weights(class_weights, fuse_parameters=False)
                outputs = model(**filtered_inputs)
                preds_tensor = outputs["logits"].float()
            elif method == "cl_mutimr_kg":
                per_task_preds = []
                for task_idx in range(current_task_idx + 1):
                    model.backbone.set_route_task(task_idx)
                    model.set_head_route_task(task_idx)
                    outputs = model(**filtered_inputs)
                    per_task_preds.append(outputs["logits"].float())
                stacked_preds = torch.stack(per_task_preds, dim=-1)
                preds_tensor = (stacked_preds * class_weights.to(device=stacked_preds.device, dtype=stacked_preds.dtype)).sum(dim=-1)
            else:
                raise ValueError(f"Unsupported KG method `{method}`")

            preds = preds_tensor.detach().cpu().numpy().reshape(-1)
            target_vals_np = target_vals.float().cpu().numpy().reshape(-1)
            all_preds.extend(preds.tolist())
            all_target_vals.extend(target_vals_np.tolist())

            class_weights_cpu = class_weights.detach().cpu().numpy()
            for row_idx, (pred, target) in enumerate(zip(preds.tolist(), target_vals_np.tolist())):
                kg_row = [float(x) for x in class_weights_cpu[row_idx].tolist()]
                records.append(
                    {
                        "index": sample_index,
                        "pred": float(pred),
                        "target": float(target),
                        "route_class_weights": kg_row,
                        "route_selected_index": int(np.argmax(kg_row)),
                    }
                )
                if eval_route in KG_EVAL_ROUTES:
                    records[-1]["kg_weights"] = kg_row
                    records[-1]["kg_selected_index"] = int(np.argmax(kg_row))
                sample_index += 1

            if hasattr(model, "clear_head_route"):
                model.clear_head_route()
            if hasattr(model.backbone, "set_route_task"):
                model.backbone.set_route_task(current_task_idx)

    all_preds_arr = np.asarray(all_preds, dtype=np.float64)
    all_target_vals_arr = np.asarray(all_target_vals, dtype=np.float64)
    pearson, spearman = _safe_corr_pair(all_target_vals_arr, all_preds_arr)
    metrics = {
        "pearson": pearson,
        "spearman": spearman,
        "num_samples": len(all_target_vals_arr),
        "score_source": "kg_pred" if eval_route in KG_EVAL_ROUTES else f"{eval_route}_pred",
        "eval_route": eval_route,
    }
    if kg_json_path:
        metrics["kg_json"] = kg_json_path
    return metrics, records

def _build_route_class_weights(
    *,
    gate_logits: torch.Tensor,
    route_info: Dict[str, object],
    momentum_state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    route = str(route_info["eval_route"]).strip().lower()
    num_classes = int(gate_logits.shape[-1])
    if route == "oracle":
        oracle_task_idx = int(route_info["oracle_task_idx"])
        oracle_idx = torch.full(
            (gate_logits.shape[0],),
            oracle_task_idx,
            device=gate_logits.device,
            dtype=torch.long,
        )
        weights = torch.zeros(oracle_idx.shape[0], num_classes, device=oracle_idx.device, dtype=torch.float32)
        weights.scatter_(1, oracle_idx.view(-1, 1), 1.0)
        return weights, momentum_state
    if route == "top1":
        top1_idx = torch.argmax(gate_logits, dim=-1)
        weights = torch.zeros(top1_idx.shape[0], num_classes, device=top1_idx.device, dtype=torch.float32)
        weights.scatter_(1, top1_idx.view(-1, 1), 1.0)
        return weights, momentum_state
    if route == "softmax":
        return torch.softmax(gate_logits, dim=-1), momentum_state
    if route in SCORE_SOFTMAX_EVAL_ROUTES:
        return torch.softmax(gate_logits, dim=-1), momentum_state
    if route == "momentum_softmax":
        beta = float(route_info.get("momentum_beta", 0.9))
        beta = min(max(beta, 0.0), 0.999999)
        fused_logits_rows: List[torch.Tensor] = []
        next_state = momentum_state
        for row in gate_logits:
            row = row.detach().to(dtype=torch.float32)
            if next_state is None:
                next_state = row
            else:
                next_state = beta * next_state + (1.0 - beta) * row
            fused_logits_rows.append(next_state)
        fused_logits = torch.stack(fused_logits_rows, dim=0)
        return torch.softmax(fused_logits, dim=-1), next_state
    raise ValueError(f"Unsupported shared-specific eval route={route}")


def _build_oracle_route_class_weights(
    *,
    batch_size: int,
    num_classes: int,
    oracle_task_idx: int,
    device: torch.device,
) -> torch.Tensor:
    if oracle_task_idx < 0 or oracle_task_idx >= num_classes:
        raise ValueError(
            f"Invalid oracle_task_idx={oracle_task_idx}; expected 0 <= oracle_task_idx < {num_classes}"
        )
    oracle_idx = torch.full((batch_size,), oracle_task_idx, device=device, dtype=torch.long)
    weights = torch.zeros(batch_size, num_classes, device=device, dtype=torch.float32)
    weights.scatter_(1, oracle_idx.view(-1, 1), 1.0)
    return weights


def _build_aggregate_route_class_weights(
    *,
    batch_size: int,
    num_classes: int,
    route: str,
    device: torch.device,
) -> torch.Tensor:
    if num_classes <= 0:
        raise ValueError(f"Invalid aggregate route class count={num_classes}")
    fill_value = 1.0 / float(num_classes) if route == "average" else 1.0
    return torch.full((batch_size, num_classes), fill_value, device=device, dtype=torch.float32)


def _predict_shared_specific_task_score_matrix(
    *,
    model: RIQA,
    filtered_inputs: Dict[str, object],
    num_tasks: int,
) -> torch.Tensor:
    per_task_preds: List[torch.Tensor] = []
    for task_idx in range(int(num_tasks)):
        model.backbone.set_route_task(task_idx)
        outputs = model(**filtered_inputs)
        per_task_preds.append(outputs["logits"].float())
    return torch.stack(per_task_preds, dim=-1)


def evaluate_shared_specific_raw_route(
    *,
    model: RIQA,
    dataloader: DataLoader,
    route_info: Dict[str, object],
    device: str | torch.device,
    gate_cache_batches: Optional[List[Dict[str, object]]] = None,
    kg_state: Optional[Dict[str, object]] = None,
    expected_task_count: Optional[int] = None,
    kg_json_path: Optional[str] = None,
) -> Tuple[Dict[str, object], List[Dict]]:
    route = str(route_info["eval_route"]).strip().lower()
    device_obj = device if isinstance(device, torch.device) else torch.device(device)
    if gate_cache_batches is not None and route in {"top1", "softmax", "momentum_softmax", "score_softmax"}:
        return evaluate_shared_specific_cached_route(
            model=model,
            dataloader=dataloader,
            route_info=route_info,
            device=device,
            gate_cache_batches=gate_cache_batches,
        )

    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    all_preds: List[float] = []
    all_target_vals: List[float] = []
    records: List[Dict] = []
    gate_correct = 0
    gate_total = 0
    confusion: Dict[int, Dict[int, int]] = {}
    sample_index = 0
    momentum_state: Optional[torch.Tensor] = None

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            model_inputs = move_batch_to_device(batch, device)
            target_vals = model_inputs["target_vals"].float().cpu().numpy().reshape(-1)
            task_idx = model_inputs.get("task_idx", None)
            raw_batch = model_inputs.get("raw_batch", None)
            model.backbone.set_gate_image_batch(model_inputs.get("raw_batch", None))
            filtered_inputs = filter_model_inputs(model_inputs)

            route = str(route_info["eval_route"]).strip().lower()
            gate_source = str(route_info.get("gate_eval_source", "no_lora")).strip().lower()
            if route == "shared_only":
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                try:
                    model.backbone.set_route_shared_only()
                    shared_outputs = model(**filtered_inputs)
                    final_preds = shared_outputs["logits"].float()
                finally:
                    if hasattr(model.backbone, "set_gate_output_enabled"):
                        model.backbone.set_gate_output_enabled(True)
                gate_logits = None
                gate_values = None
                route_class_weights = None
            elif route == "oracle":
                oracle_task_idx = int(route_info["oracle_task_idx"])
                route_class_weights = _build_oracle_route_class_weights(
                    batch_size=int(target_vals.shape[0]),
                    num_classes=int(getattr(model.backbone, "current_task_idx", 0)) + 1,
                    oracle_task_idx=oracle_task_idx,
                    device=device_obj,
                )
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                try:
                    model.backbone.set_route_external_class_weights(route_class_weights)
                    routed_outputs = model(**filtered_inputs)
                    final_preds = routed_outputs["logits"].float()
                finally:
                    if hasattr(model.backbone, "set_gate_output_enabled"):
                        model.backbone.set_gate_output_enabled(True)
                    model.backbone.set_route_shared_only()
                gate_logits = None
                gate_values = None
            elif route in KG_EVAL_ROUTES:
                if kg_state is None:
                    raise RuntimeError(f"eval_route={route} requires a loaded KG probability state.")
                if expected_task_count is None:
                    raise RuntimeError(f"eval_route={route} requires expected_task_count.")
                route_class_weights = build_kg_class_weights_from_raw_batch(
                    raw_batch=raw_batch,
                    state=kg_state,
                    expected_task_count=int(expected_task_count),
                    device=device_obj,
                    target_task_order=str(route_info.get("kg_target_task_order", "")) or None,
                )
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                model.backbone.set_route_external_class_weights(route_class_weights)
                routed_outputs = model(**filtered_inputs)
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(True)
                final_preds = routed_outputs["logits"].float()
                gate_logits = None
                gate_values = None
                model.backbone.set_route_shared_only()
            elif route in AGGREGATE_EVAL_ROUTES:
                route_class_weights = _build_aggregate_route_class_weights(
                    batch_size=int(target_vals.shape[0]),
                    num_classes=int(getattr(model.backbone, "current_task_idx", 0)) + 1,
                    route=route,
                    device=device_obj,
                )
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                try:
                    model.backbone.set_route_external_class_weights(route_class_weights)
                    routed_outputs = model(**filtered_inputs)
                    final_preds = routed_outputs["logits"].float()
                finally:
                    if hasattr(model.backbone, "set_gate_output_enabled"):
                        model.backbone.set_gate_output_enabled(True)
                    model.backbone.set_route_shared_only()
                gate_logits = None
                gate_values = None
            elif route in SCORE_SOFTMAX_EVAL_ROUTES:
                if kg_state is not None:
                    if expected_task_count is None:
                        raise RuntimeError(f"eval_route={route} with KG weights requires expected_task_count.")
                    route_class_weights = build_kg_class_weights_from_raw_batch(
                        raw_batch=raw_batch,
                        state=kg_state,
                        expected_task_count=int(expected_task_count),
                        device=device_obj,
                        target_task_order=str(route_info.get("kg_target_task_order", "")) or None,
                    )
                    gate_logits = None
                    gate_values = None
                else:
                    if route != "score_softmax":
                        raise RuntimeError(f"eval_route={route} requires a loaded KG probability state.")
                    model.backbone.set_active_gate_source(gate_source)
                    if gate_source == "no_lora":
                        model.backbone.set_route_no_lora()
                    elif gate_source == "shared_only":
                        model.backbone.set_route_shared_only()
                    elif gate_source in {"qwen3_vl_embedding_2b", "scnn"}:
                        model.backbone.set_route_no_lora()
                    else:
                        raise ValueError(f"Unsupported gate source `{gate_source}`")
                    gate_outputs = model(**filtered_inputs)
                    gate_logits = gate_outputs.get("gate_logits", None)
                    gate_values = gate_outputs.get("gate_vals", None)
                    if gate_logits is None:
                        raise RuntimeError(
                            f"Gate logits are required for {route} routing with gate_source={gate_source}."
                        )
                    route_class_weights, momentum_state = _build_route_class_weights(
                        gate_logits=gate_logits,
                        route_info=route_info,
                        momentum_state=momentum_state,
                    )
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                try:
                    task_score_matrix = _predict_shared_specific_task_score_matrix(
                        model=model,
                        filtered_inputs=filtered_inputs,
                        num_tasks=int(route_class_weights.shape[-1]),
                    )
                    final_preds = (
                        task_score_matrix
                        * route_class_weights.to(device=task_score_matrix.device, dtype=task_score_matrix.dtype)
                    ).sum(dim=-1)
                finally:
                    if hasattr(model.backbone, "set_gate_output_enabled"):
                        model.backbone.set_gate_output_enabled(True)
                    model.backbone.set_route_shared_only()
            else:
                if route not in {"top1", "softmax", "momentum_softmax"}:
                    raise ValueError(f"Unsupported shared-specific eval route={route}")
                model.backbone.set_active_gate_source(gate_source)
                if gate_source == "no_lora":
                    model.backbone.set_route_no_lora()
                elif gate_source == "shared_only":
                    model.backbone.set_route_shared_only()
                elif gate_source in {"qwen3_vl_embedding_2b", "scnn"}:
                    model.backbone.set_route_no_lora()
                else:
                    raise ValueError(f"Unsupported gate source `{gate_source}`")
                gate_outputs = model(**filtered_inputs)
                gate_logits = gate_outputs.get("gate_logits", None)
                gate_values = gate_outputs.get("gate_vals", None)
                if gate_logits is None:
                    raise RuntimeError(
                        f"Gate logits are required for non-shared_only routing with gate_source={gate_source}."
                    )
                route_class_weights, momentum_state = _build_route_class_weights(
                    gate_logits=gate_logits,
                    route_info=route_info,
                    momentum_state=momentum_state,
                )
                model.backbone.set_route_external_class_weights(route_class_weights)
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(False)
                routed_outputs = model(**filtered_inputs)
                if hasattr(model.backbone, "set_gate_output_enabled"):
                    model.backbone.set_gate_output_enabled(True)
                final_preds = routed_outputs["logits"].float()
                model.backbone.set_route_shared_only()

            preds = final_preds.detach().cpu().numpy().reshape(-1)
            all_preds.extend(preds.tolist())
            all_target_vals.extend(target_vals.tolist())

            if gate_logits is not None and task_idx is not None:
                task_cpu = task_idx.detach().cpu().reshape(-1)
                pred_task = torch.argmax(gate_logits.detach(), dim=-1).reshape(-1).cpu()
                gate_correct += int((pred_task == task_cpu).sum().item())
                gate_total += int(task_cpu.numel())
                for gold, pred in zip(task_cpu.tolist(), pred_task.tolist()):
                    confusion.setdefault(int(gold), {})
                    confusion[int(gold)][int(pred)] = confusion[int(gold)].get(int(pred), 0) + 1

            gate_logits_cpu = gate_logits.detach().cpu() if gate_logits is not None else None
            gate_values_cpu = gate_values.detach().cpu() if gate_values is not None else None
            route_weights_cpu = route_class_weights.detach().cpu() if route_class_weights is not None else None
            for row_idx, (pred, target) in enumerate(zip(preds.tolist(), target_vals.tolist())):
                record = {
                    "index": sample_index,
                    "pred": float(pred),
                    "target": float(target),
                }
                if gate_values_cpu is not None:
                    gate_row = [float(x) for x in gate_values_cpu[row_idx].tolist()]
                    record["gate_softmax"] = gate_row
                    record["gate_selected_index"] = int(np.argmax(gate_row))
                if gate_logits_cpu is not None:
                    record["gate_logits"] = [float(x) for x in gate_logits_cpu[row_idx].tolist()]
                if route_weights_cpu is not None:
                    route_row = [float(x) for x in route_weights_cpu[row_idx].tolist()]
                    record["route_class_weights"] = route_row
                    record["route_selected_index"] = int(np.argmax(route_weights_cpu[row_idx].numpy()))
                    if route in KG_EVAL_ROUTES or (route in SCORE_SOFTMAX_EVAL_ROUTES and kg_state is not None):
                        record["kg_weights"] = route_row
                if route in SCORE_SOFTMAX_EVAL_ROUTES and "task_score_matrix" in locals():
                    task_scores_cpu = task_score_matrix.detach().cpu()
                    record["task_scores"] = [float(x) for x in task_scores_cpu[row_idx].tolist()]
                sample_index += 1
                records.append(record)

    all_preds_arr = np.asarray(all_preds, dtype=np.float64)
    all_targets_arr = np.asarray(all_target_vals, dtype=np.float64)
    pearson, spearman = _safe_corr_pair(all_targets_arr, all_preds_arr)
    metrics = {
        "pearson": pearson,
        "spearman": spearman,
        "num_samples": len(all_targets_arr),
        "score_source": "score_softmax_pred" if route in SCORE_SOFTMAX_EVAL_ROUTES else "raw_pred",
    }
    if gate_total > 0:
        metrics["gate_acc"] = float(gate_correct / float(gate_total))
        metrics["gate_confusion"] = confusion
    if route in KG_EVAL_ROUTES.union(SCORE_SOFTMAX_EVAL_ROUTES) and kg_json_path:
        metrics["kg_json"] = str(kg_json_path)
    metrics.update(route_info)
    return metrics, records


def evaluate_shared_specific_cached_route(
    *,
    model: RIQA,
    dataloader: DataLoader,
    route_info: Dict[str, object],
    device: str | torch.device,
    gate_cache_batches: List[Dict[str, object]],
) -> Tuple[Dict[str, object], List[Dict]]:
    route = str(route_info["eval_route"]).strip().lower()
    if route not in {"top1", "softmax", "momentum_softmax", "score_softmax"}:
        raise RuntimeError(f"Only gated routes should use gate cache, got route={route}")
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    all_preds: List[float] = []
    all_target_vals: List[float] = []
    records: List[Dict] = []
    sample_index = 0
    momentum_state: Optional[torch.Tensor] = None

    if hasattr(model.backbone, "set_gate_output_enabled"):
        model.backbone.set_gate_output_enabled(False)

    try:
        num_batches_seen = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
                num_batches_seen += 1
                if batch_idx >= len(gate_cache_batches):
                    raise RuntimeError(
                        f"Gate cache exhausted at batch_idx={batch_idx}, total_cached_batches={len(gate_cache_batches)}"
                    )
                batch_cache = gate_cache_batches[batch_idx]
                gate_logits_cpu = batch_cache.get("gate_logits", None)
                gate_values_cpu = batch_cache.get("gate_values", None)

                route_weights_cpu = None
                if gate_logits_cpu is None:
                    raise RuntimeError("Gate cache is missing gate_logits for non-shared_only routing.")
                gate_logits_device = gate_logits_cpu.to(device=device, dtype=torch.float32)
                route_class_weights, momentum_state = _build_route_class_weights(
                    gate_logits=gate_logits_device,
                    route_info=route_info,
                    momentum_state=momentum_state,
                )
                route_weights_cpu = route_class_weights.detach().cpu()

                model_inputs = move_batch_to_device(batch, device)
                target_vals_cpu = model_inputs["target_vals"].float().detach().cpu().reshape(-1)
                model.backbone.set_gate_image_batch(model_inputs.get("raw_batch", None))
                filtered_inputs = filter_model_inputs(model_inputs)
                if route in SCORE_SOFTMAX_EVAL_ROUTES:
                    task_score_matrix = _predict_shared_specific_task_score_matrix(
                        model=model,
                        filtered_inputs=filtered_inputs,
                        num_tasks=int(route_class_weights.shape[-1]),
                    )
                    preds_tensor = (
                        task_score_matrix
                        * route_class_weights.to(device=task_score_matrix.device, dtype=task_score_matrix.dtype)
                    ).sum(dim=-1)
                    task_scores_cpu = task_score_matrix.detach().cpu()
                else:
                    model.backbone.set_route_external_class_weights(route_class_weights)
                    routed_outputs = model(**filtered_inputs)
                    preds_tensor = routed_outputs["logits"].float()
                    task_scores_cpu = None
                preds_cpu = preds_tensor.detach().cpu().reshape(-1)
                model.backbone.set_route_shared_only()

                preds = preds_cpu.numpy().reshape(-1)
                target_vals = target_vals_cpu.numpy().reshape(-1)
                all_preds.extend(preds.tolist())
                all_target_vals.extend(target_vals.tolist())

                for row_idx, (pred, target) in enumerate(zip(preds.tolist(), target_vals.tolist())):
                    record = {
                        "index": sample_index,
                        "pred": float(pred),
                        "target": float(target),
                    }
                    if gate_values_cpu is not None:
                        gate_row = [float(x) for x in gate_values_cpu[row_idx].tolist()]
                        record["gate_softmax"] = gate_row
                        record["gate_selected_index"] = int(np.argmax(gate_row))
                    if gate_logits_cpu is not None:
                        record["gate_logits"] = [float(x) for x in gate_logits_cpu[row_idx].tolist()]
                    if route_weights_cpu is not None:
                        route_row = route_weights_cpu[row_idx]
                        record["route_class_weights"] = [float(x) for x in route_row.tolist()]
                        record["route_selected_index"] = int(np.argmax(route_row.numpy()))
                    if task_scores_cpu is not None:
                        record["task_scores"] = [float(x) for x in task_scores_cpu[row_idx].tolist()]
                    records.append(record)
                    sample_index += 1
    finally:
        if hasattr(model.backbone, "set_gate_output_enabled"):
            model.backbone.set_gate_output_enabled(True)
        model.backbone.set_route_shared_only()

    if num_batches_seen != len(gate_cache_batches):
        raise RuntimeError(
            f"Gate cache batch count mismatch: dataloader_seen={num_batches_seen}, "
            f"cached_batches={len(gate_cache_batches)}"
        )

    all_preds_arr = np.asarray(all_preds, dtype=np.float64)
    all_targets_arr = np.asarray(all_target_vals, dtype=np.float64)
    pearson, spearman = _safe_corr_pair(all_targets_arr, all_preds_arr)
    metrics = {
        "pearson": pearson,
        "spearman": spearman,
        "num_samples": len(all_targets_arr),
        "score_source": "score_softmax_pred" if route in SCORE_SOFTMAX_EVAL_ROUTES else "raw_pred",
    }
    metrics.update(_compute_gate_stats_from_cache(gate_cache_batches))
    metrics.update(route_info)
    return metrics, records


def evaluate_and_save_shared_specific_bundle(
    *,
    model: RIQA,
    dataloader: DataLoader,
    cfg: RIQAConfig,
    ds_cfg: DatasetConfig,
    output_dir: str,
    device: str | torch.device,
) -> Tuple[Dict[str, object], List[Dict]]:
    oracle_task_idx = getattr(cfg, "oracle_task_idx", None)
    if oracle_task_idx is not None:
        oracle_task_idx = int(oracle_task_idx)
        if oracle_task_idx < 0 or oracle_task_idx > int(getattr(cfg, "cl_task_idx", 0)):
            oracle_task_idx = None
    else:
        test_json = getattr(ds_cfg, "test_json", None)
        dataset_name = None
        if test_json:
            try:
                dataset_name = os.path.basename(os.path.dirname(os.path.abspath(test_json)))
            except Exception:
                dataset_name = None
        if dataset_name in DEFAULT_TASK_ORDER:
            oracle_task_idx = DEFAULT_TASK_ORDER.index(dataset_name)
            if oracle_task_idx > int(getattr(cfg, "cl_task_idx", 0)):
                oracle_task_idx = None

    base_dir = os.path.abspath(output_dir)
    method = str(getattr(cfg, "cl_method", "")).strip().lower()
    gate_source = _resolve_gate_eval_source(cfg, model.backbone) if method == "cs_lora" else None
    ordered_experiment = _is_ordered_experiment(cfg, output_dir)
    primary_route = "shared_only" if method in {"cs_lora", "cs_lora_lwf"} else "softmax"
    variant_specs: List[Tuple[str, Dict[str, object]]] = []
    if method in {"cs_lora", "cs_lora_lwf"}:
        variant_specs.append((f"{base_dir}__shared_only", {"eval_route": "shared_only"}))
    if int(getattr(cfg, "cl_task_idx", 0)) > 0 and method == "cs_lora":
        for eval_route in ("top1", "softmax"):
            variant_specs.append(
                (
                    f"{base_dir}__{eval_route}",
                    {
                        "eval_route": eval_route,
                        "gate_eval_source": gate_source if gate_source is not None else "shared_only",
                    },
                )
            )
    if method in {"cs_lora", "cs_lora_lwf"}:
        for eval_route in AGGREGATE_EVAL_ROUTE_ORDER:
            variant_specs.append((f"{base_dir}__{eval_route}", {"eval_route": eval_route}))
    if int(getattr(cfg, "cl_task_idx", 0)) > 0 and method in {"cs_lora", "cs_lora_lwf"}:
        if method == "cs_lora" or not ordered_experiment:
            score_route_info: Dict[str, object] = {"eval_route": "score_softmax"}
            if method == "cs_lora":
                score_route_info["gate_eval_source"] = gate_source if gate_source is not None else "shared_only"
                score_route_info["score_weight_source"] = "gate_softmax"
            else:
                score_route_info["score_weight_source"] = "kg"
            variant_specs.append((f"{base_dir}__score_softmax", score_route_info))
            if not ordered_experiment:
                for eval_route in ("i_score_softmax", "d_score_softmax"):
                    variant_specs.append(
                        (
                            f"{base_dir}__{eval_route}",
                            {
                                "eval_route": eval_route,
                                "score_weight_source": SCORE_SOFTMAX_KG_ROUTE[eval_route],
                            },
                        )
                    )
    if int(getattr(cfg, "cl_task_idx", 0)) > 0:
        for eval_route in _kg_eval_routes_for_gated_bundle(
            method,
            gate_source if gate_source is not None else "shared_only",
            ordered_experiment=ordered_experiment,
        ):
            variant_specs.append((f"{base_dir}__{eval_route}", {"eval_route": eval_route}))
    if oracle_task_idx is not None:
        route_info: Dict[str, object] = {
            "eval_route": "oracle",
            "oracle_task_idx": int(oracle_task_idx),
        }
        if 0 <= oracle_task_idx < len(DEFAULT_TASK_ORDER):
            route_info["oracle_task_name"] = str(DEFAULT_TASK_ORDER[int(oracle_task_idx)])
        variant_specs.append((f"{base_dir}__oracle", route_info))

    primary_metrics: Optional[Dict[str, object]] = None
    primary_predictions: Optional[List[Dict]] = None
    kg_state: Optional[Dict[str, object]] = None
    kg_json_path: Optional[str] = None
    gate_cache_batches: Optional[List[Dict[str, object]]] = None
    for variant_output_dir, route_info in variant_specs:
        route = str(route_info["eval_route"]).strip().lower()
        if _is_eval_output_complete(variant_output_dir):
            print(f"[SKIP][EVAL-BUNDLE] existing outputs found: {variant_output_dir}")
            metrics, predictions = _load_existing_eval_outputs(variant_output_dir)
            if route == primary_route:
                primary_metrics = metrics
                primary_predictions = predictions
            continue
        variant_kg_state = None
        variant_expected_task_count = None
        variant_kg_json_path = None
        score_softmax_kg_route = _score_softmax_kg_route(route, method)
        route_uses_kg = route in KG_EVAL_ROUTES or score_softmax_kg_route is not None
        if route_uses_kg:
            if route in KG_EVAL_ROUTES:
                variant_kg_state = _load_kg_state_for_eval(cfg, ds_cfg, eval_route=route)
                variant_kg_json_path = str(variant_kg_state.get("path", ""))
            else:
                assert score_softmax_kg_route is not None
                if score_softmax_kg_route == "kg":
                    if kg_state is None:
                        kg_state = _load_kg_state_for_eval(cfg, ds_cfg, eval_route=score_softmax_kg_route)
                        kg_json_path = str(kg_state.get("path", ""))
                    variant_kg_state = kg_state
                    variant_kg_json_path = kg_json_path
                else:
                    variant_kg_state = _load_kg_state_for_eval(cfg, ds_cfg, eval_route=score_softmax_kg_route)
                    variant_kg_json_path = str(variant_kg_state.get("path", ""))
            variant_expected_task_count = int(getattr(cfg, "cl_task_idx", 0)) + 1
        variant_gate_cache_batches = None
        route_uses_gate_cache = route in {"top1", "softmax", "momentum_softmax"} or (
            route == "score_softmax" and method == "cs_lora"
        )
        if route_uses_gate_cache:
            if gate_cache_batches is None:
                gate_cache_batches = _load_or_build_shared_specific_gate_cache(
                    model=model,
                    dataloader=dataloader,
                    cfg=cfg,
                    ds_cfg=ds_cfg,
                    output_dir=output_dir,
                    device=device,
                )
            variant_gate_cache_batches = gate_cache_batches
        metrics, predictions = evaluate_shared_specific_raw_route(
            model=model,
            dataloader=dataloader,
            route_info=route_info,
            device=device,
            gate_cache_batches=variant_gate_cache_batches,
            kg_state=variant_kg_state,
            expected_task_count=variant_expected_task_count,
            kg_json_path=variant_kg_json_path,
        )
        save_eval_outputs(variant_output_dir, metrics, predictions)
        if route == primary_route:
            primary_metrics = metrics
            primary_predictions = predictions

    if primary_metrics is None or primary_predictions is None:
        raise RuntimeError(f"Failed to generate {primary_route} output while saving shared-specific bundle")
    return primary_metrics, primary_predictions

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
    if str(getattr(cfg, "eval_route", "softmax")).strip().lower() == "oracle" and cfg.oracle_task_idx is not None:
        ds_cfg.cl_task_idx = int(cfg.oracle_task_idx)
    else:
        ds_cfg.cl_task_idx = cfg.cl_task_idx

    backbone, processor = make_backbone(cfg)
    model = RIQA(cfg, backbone)
    if cfg.checkpoint is not None:
        load_checkpoint(cfg, model)

    data_processor = DatasetProcessor(cfg=ds_cfg)
    test_dataset = data_processor.get_dataset(split="test")
    collator = make_collator(cfg, processor)
    dataloader_kwargs = {
        "dataset": test_dataset,
        "batch_size": cfg.test_batch_size,
        "shuffle": False,
        "collate_fn": collator,
        "num_workers": cfg.test_workers,
    }
    if cfg.test_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 2
        dataloader_kwargs["persistent_workers"] = True
    test_loader = DataLoader(**dataloader_kwargs)

    output_dir = cfg.output if cfg.output is not None else (cfg.checkpoint if cfg.checkpoint is not None else os.getcwd())
    device = resolve_runtime_device(cfg)
    method = str(cfg.cl_method).strip().lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported cl_method={cfg.cl_method}. Expected one of: {sorted(SUPPORTED_METHODS)}")
    eval_route_explicit = _is_eval_route_explicitly_set()
    cl_task_idx = int(getattr(cfg, "cl_task_idx", 0))
    gate_source = _resolve_gate_eval_source(cfg, model.backbone) if method == "cs_lora" else None
    explicit_eval_route = str(getattr(cfg, "eval_route", "softmax")).strip().lower()
    if method == "cs_lora_lwf" and not eval_route_explicit:
        explicit_eval_route = "shared_only"
        cfg.eval_route = "shared_only"
    if (
        method == "cs_lora"
        and explicit_eval_route in {"top1", "softmax", "momentum_softmax"}
    ) or (method == "cs_lora" and explicit_eval_route == "score_softmax"):
        load_gate_checkpoint(cfg, model, gate_source=gate_source)
    if _uses_kg_eval(method):
        metrics, predictions = evaluate_kg_method(
            model=model,
            dataloader=test_loader,
            cfg=cfg,
            ds_cfg=ds_cfg,
            device=device,
        )
        save_eval_outputs(output_dir, metrics, predictions)
    elif _should_auto_run_gated_bundle(
        method=method,
        cl_task_idx=cl_task_idx,
        eval_route_explicit=eval_route_explicit,
    ):
        metrics, predictions = evaluate_and_save_shared_specific_bundle(
            model=model,
            dataloader=test_loader,
            cfg=cfg,
            ds_cfg=ds_cfg,
            output_dir=output_dir,
            device=device,
        )
    elif method in {"cs_lora", "cs_lora_lwf"}:
        if not eval_route_explicit and cl_task_idx <= 0:
            if method in {"cs_lora", "cs_lora_lwf"}:
                route_info = {"eval_route": "shared_only", "gate_eval_source": gate_source}
                metrics, predictions = evaluate_shared_specific_raw_route(
                    model=model,
                    dataloader=test_loader,
                    route_info=route_info,
                    device=device,
                    gate_cache_batches=None,
                )
            else:
                metrics, predictions = evaluate_model(model, test_loader, device=device)
        else:
            route_info = _resolve_shared_specific_eval_route(cfg)
            if method == "cs_lora_lwf" and str(route_info["eval_route"]).strip().lower() not in {
                "shared_only",
                "oracle",
                *AGGREGATE_EVAL_ROUTES,
                *SCORE_SOFTMAX_EVAL_ROUTES,
                *KG_EVAL_ROUTES,
            }:
                raise ValueError(
                    "cs_lora_lwf only supports eval_route=shared_only|oracle|average|sum|kg|i_kg|d_kg|scnn_kg|qwen_eb_kg|score_softmax|i_score_softmax|d_score_softmax."
                )
            route_info["gate_eval_source"] = gate_source
            gate_cache_batches = None
            kg_state = None
            kg_json_path = None
            route = str(route_info["eval_route"]).strip().lower()
            score_softmax_kg_route = _score_softmax_kg_route(route, method)
            if route in KG_EVAL_ROUTES or score_softmax_kg_route is not None:
                if _is_ordered_experiment(cfg, output_dir):
                    raise ValueError(f"eval_route={route} is disabled for order-based experiments.")
                kg_state = _load_kg_state_for_eval(
                    cfg,
                    ds_cfg,
                    eval_route=route if route in KG_EVAL_ROUTES else str(score_softmax_kg_route),
                )
                kg_json_path = str(kg_state.get("path", ""))
                if route in SCORE_SOFTMAX_EVAL_ROUTES:
                    route_info["score_weight_source"] = str(score_softmax_kg_route)
                else:
                    route_info["score_weight_source"] = route_info.get("score_weight_source", route)
            elif route in {"top1", "softmax", "momentum_softmax"} or (route == "score_softmax" and method == "cs_lora"):
                if route == "score_softmax":
                    route_info["score_weight_source"] = "gate_softmax"
                gate_cache_batches = _load_or_build_shared_specific_gate_cache(
                    model=model,
                    dataloader=test_loader,
                    cfg=cfg,
                    ds_cfg=ds_cfg,
                    output_dir=output_dir,
                    device=device,
                )
            metrics, predictions = evaluate_shared_specific_raw_route(
                model=model,
                dataloader=test_loader,
                route_info=route_info,
                device=device,
                gate_cache_batches=gate_cache_batches,
                kg_state=kg_state,
                expected_task_count=cl_task_idx + 1,
                kg_json_path=kg_json_path,
            )
        save_eval_outputs(output_dir, metrics, predictions)
    else:
        metrics, predictions = evaluate_model(model, test_loader, device=device)
        save_eval_outputs(output_dir, metrics, predictions)

if __name__ == "__main__":
    main()
