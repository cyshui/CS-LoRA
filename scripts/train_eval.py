#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List

DEFAULT_TRAIN_DATASETS = ["koniq", "kadid", "pipal", "agiqa"]
DEFAULT_TEST_DATASETS = ["koniq", "kadid", "pipal", "agiqa", "aigiqa20k", "livew", "spaq", "tid2013", "bid", "csiq"]
ORDER_PRESETS = {
    "order1": ["koniq", "kadid", "pipal", "agiqa"],
    "order2": ["koniq", "pipal", "kadid", "agiqa"],
    "order3": ["kadid", "koniq", "pipal", "agiqa"],
    "order4": ["kadid", "pipal", "agiqa", "koniq"],
    "order5": ["agiqa", "pipal", "kadid", "koniq"],
    "order6": ["pipal", "agiqa", "koniq", "kadid"],
}


def _has_order_token(value: str | Path | None) -> bool:
    if value is None:
        return False
    parts = [part for part in str(value).strip().lower().split("_") if part]
    return any(part.startswith("order") and part[5:].isdigit() for part in parts)

ALL_EXPREINCENS = [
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
    "cs_lora_r200",
    "cs_lora_r400_nodistill",
    "cs_lora_r1000_s128t16",
    "cs_lora_r1000_s128t16_qwenembedding",
    "joint_learning",
]

RECOMMENDED_EXPERIMENTS = [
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
    "cs_lora_r400",
    "joint_learning",
]
ORDERED_CL_ER_EXPERIMENTS = [f"cl_er_order{idx}" for idx in range(2, 7)]
ORDERED_CL_MUTIMR_KG_EXPERIMENTS = [f"cl_mutimr_kg_order{idx}" for idx in range(2, 7)]
ALL_EXPREINCENS.extend(ORDERED_CL_ER_EXPERIMENTS)
ALL_EXPREINCENS.extend(ORDERED_CL_MUTIMR_KG_EXPERIMENTS)

BASE_REPLAY_METHODS = {
    "cs_lora",
    "cl_er",
}

CS_LORA_METHOD = "cs_lora"
GATE_EVAL_SOURCES = (
    "qwen3_vl_embedding_2b",
    "shared_only",
    "no_lora",
    "scnn",
)
GATE_EVAL_SOURCE_ALIASES = {
    "qwenembedding": "qwen3_vl_embedding_2b",
    "sharedonly": "shared_only",
    "nolora": "no_lora",
    "scnn": "scnn",
}
CANONICAL_GATE_EVAL_SOURCE_TOKENS = {
    "qwen3_vl_embedding_2b": "qwenembedding",
    "shared_only": "sharedonly",
    "no_lora": "nolora",
    "scnn": "scnn",
}
KG_EVAL_ROUTE_FILENAMES = {
    "kg": "kg_probs.json",
    "i_kg": "i_kg_probs.json",
    "d_kg": "d_kg_probs.json",
    "scnn_kg": "scnn_kg_probs.json",
    "qwen_eb_kg": "qwen_eb_kg_probs.json",
    "score_softmax": "kg_probs.json",
    "i_score_softmax": "i_kg_probs.json",
    "d_score_softmax": "d_kg_probs.json",
}
KG_EVAL_ROUTES = ("kg", "i_kg", "d_kg", "scnn_kg", "qwen_eb_kg")
IMAGE_EMBEDDING_KG_EVAL_ROUTES = ("scnn_kg", "qwen_eb_kg")
AGGREGATE_EVAL_ROUTES = ("average", "sum")
SCORE_SOFTMAX_EVAL_ROUTES = ("score_softmax", "i_score_softmax", "d_score_softmax")
KG_ONLY_EVAL_METHODS = {
    "cl_singlemr_kg",
    "cl_singlemr_lwf_kg",
    "cl_mutimr_kg",
}


@dataclass
class MethodVariant:
    method: str
    variant_name: str
    train_variant_name: str
    train_datasets: List[str] | None = None
    order_name: str | None = None
    adapter_strategy: str = "multi"
    freeze_prev_adapters: bool = True
    gate_eval_source: str = "shared_only"
    eval_only: bool = False
    enable_stage1_distill: bool = True
    distill_use_mse: bool = True
    enable_stage2_specific: bool = True
    enable_gate_stage: bool = True
    replay_total_len: int | None = None
    shared_lora_r: int | None = None
    task_lora_r: int | None = None
    lambda_lwf: float | None = None
    eval_route: str | None = None


def run_cmd(args: List[str], cwd: Path):
    print("[CMD]", " ".join(args))
    subprocess.run(args, cwd=str(cwd), check=True)


def _build_replay_source_json_from_eval(pred_json: Path, source_json: Path, output_json: Path, task_idx: int, source_name: str):
    with open(pred_json, "r", encoding="utf-8") as f:
        pred_rows = json.load(f)
    with open(source_json, "r", encoding="utf-8") as f:
        source_rows = json.load(f)

    if not isinstance(pred_rows, list) or not isinstance(source_rows, list):
        raise ValueError(f"Replay source build expects list jsons: pred={pred_json}, source={source_json}")

    index_to_pred = {}
    for rec in pred_rows:
        if not isinstance(rec, dict):
            continue
        idx = rec.get("index")
        pred = rec.get("pred")
        if not isinstance(idx, int) or idx < 0 or idx >= len(source_rows) or pred is None:
            continue
        try:
            index_to_pred[idx] = float(pred)
        except (TypeError, ValueError):
            continue

    replay_rows = []
    for idx, row in enumerate(source_rows):
        if idx not in index_to_pred or not isinstance(row, dict):
            continue
        replay_row = dict(row)
        replay_row["replay_score"] = float(index_to_pred[idx])
        replay_row["gt_score"] = float(row.get("gt_score", row.get("label")))
        replay_row["task_idx"] = int(task_idx)
        replay_row["source_idx"] = int(task_idx)
        replay_row["source_name"] = str(source_name)
        replay_row["sample_index"] = int(idx)
        replay_rows.append(replay_row)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(replay_rows, f, ensure_ascii=False, indent=2)
    print(f"[INFO][REPLAY-CACHE] wrote replay source json: {output_json}")


def _build_current_task_distill_source_json_from_eval(
    pred_json: Path,
    source_json: Path,
    output_json: Path,
    task_idx: int,
    source_name: str,
):
    _build_replay_source_json_from_eval(
        pred_json=pred_json,
        source_json=source_json,
        output_json=output_json,
        task_idx=task_idx,
        source_name=source_name,
    )


def _method_adapter_policy(method: str) -> tuple[str, bool]:
    normalized = str(method).strip().lower()
    if normalized in {"single", "cl_single", "cl_er", "cl_singlemr_kg", "cl_singlemr_lwf_kg", "joint_learning"}:
        return "single", False
    if normalized in {
        "cl_multi",
        "cl_multi_o",
        "cl_multi_sd",
        "cl_mutimr_kg",
        "cs_lora",
        "cs_lora_lwf",
    }:
        return "multi", True
    raise ValueError(f"Unsupported method for adapter policy: {method}")


def is_train_done(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "adapter").is_file()


def is_eval_done(out_dir: Path) -> bool:
    return (out_dir / "eval_test_metrics.json").is_file() and (out_dir / "eval_test_predictions.json").is_file()


def uses_gated_eval_bundle(method: str) -> bool:
    return str(method).strip().lower() in {"cs_lora", "cs_lora_lwf"}


def uses_kg_eval(method: str) -> bool:
    return str(method).strip().lower() in {
        "cl_singlemr_kg",
        "cl_singlemr_lwf_kg",
        "cl_mutimr_kg",
    }


def kg_eval_routes_for_variant(variant: MethodVariant) -> tuple[str, ...]:
    if str(variant.method).strip().lower() in KG_ONLY_EVAL_METHODS:
        return ("kg",)
    return KG_EVAL_ROUTES


def should_run_gated_eval_bundle(method: str, stage_idx: int) -> bool:
    return uses_gated_eval_bundle(method) and int(stage_idx) >= 0


def should_include_kg_in_gated_eval_bundle(method: str, gate_eval_source: str) -> bool:
    if _has_order_token(method):
        return False
    normalized_method = str(method).strip().lower()
    normalized_source = str(gate_eval_source).strip().lower()
    if normalized_method == "cs_lora" and normalized_source in {"scnn", "qwen3_vl_embedding_2b"}:
        return False
    return True


def kg_eval_routes_for_gated_bundle(method: str, gate_eval_source: str) -> tuple[str, ...]:
    if str(method).strip().lower() in KG_ONLY_EVAL_METHODS:
        return ("kg",)
    if should_include_kg_in_gated_eval_bundle(method, gate_eval_source):
        return KG_EVAL_ROUTES
    if _has_order_token(method):
        return ()
    return IMAGE_EMBEDDING_KG_EVAL_ROUTES


def build_gated_eval_bundle_dirs(
    base_out_dir: Path,
    method: str,
    include_oracle: bool,
    gate_eval_source: str,
    stage_idx: int,
) -> List[Path]:
    normalized_method = str(method).strip().lower()
    if normalized_method in KG_ONLY_EVAL_METHODS:
        return [Path(f"{base_out_dir}__kg")]
    required_dirs = []
    if normalized_method in {"cs_lora", "cs_lora_lwf"}:
        required_dirs.append(Path(f"{base_out_dir}__shared_only"))
        for eval_route in AGGREGATE_EVAL_ROUTES:
            required_dirs.append(Path(f"{base_out_dir}__{eval_route}"))
    if int(stage_idx) > 0 and normalized_method == "cs_lora":
        for eval_route in ("top1", "softmax"):
            required_dirs.append(Path(f"{base_out_dir}__{eval_route}"))
    if int(stage_idx) > 0 and normalized_method in {"cs_lora", "cs_lora_lwf"}:
        for eval_route in SCORE_SOFTMAX_EVAL_ROUTES:
            required_dirs.append(Path(f"{base_out_dir}__{eval_route}"))
    if int(stage_idx) > 0:
        for eval_route in kg_eval_routes_for_gated_bundle(normalized_method, gate_eval_source):
            required_dirs.append(Path(f"{base_out_dir}__{eval_route}"))
    if include_oracle:
        required_dirs.append(Path(f"{base_out_dir}__oracle"))
    return required_dirs


def _resolve_eval_output_dir(base_dir: Path, gate_eval_source: str, gated: bool) -> Path:
    return base_dir


def _variant_with_eval_route(variant: MethodVariant, eval_route: str) -> MethodVariant:
    return replace(variant, eval_route=eval_route)


def _split_gate_eval_source_suffix(experiment: str) -> tuple[str, str]:
    normalized = str(experiment).strip().lower()
    for source_name in sorted(GATE_EVAL_SOURCE_ALIASES, key=len, reverse=True):
        suffix = f"_{source_name}"
        if normalized.endswith(suffix):
            base_experiment = normalized[: -len(suffix)]
            if not base_experiment:
                raise ValueError(f"Invalid experiment name `{experiment}`")
            return base_experiment, GATE_EVAL_SOURCE_ALIASES[source_name]
    return normalized, "no_lora"


def _canonical_gate_eval_source_token(source_name: str) -> str:
    normalized = str(source_name).strip().lower()
    if normalized not in CANONICAL_GATE_EVAL_SOURCE_TOKENS:
        raise ValueError(f"Unsupported gate_eval_source={source_name}")
    return CANONICAL_GATE_EVAL_SOURCE_TOKENS[normalized]


def _canonicalize_experiment_name(base_experiment: str, gate_eval_source: str, gate_source_explicit: bool) -> str:
    if str(base_experiment).strip().lower().startswith(CS_LORA_METHOD) and str(gate_eval_source).strip().lower() == "shared_only":
        return base_experiment
    if not gate_source_explicit:
        return base_experiment
    return f"{base_experiment}_{_canonical_gate_eval_source_token(gate_eval_source)}"


def _split_order_suffix(experiment: str) -> tuple[str, str | None]:
    normalized = str(experiment).strip().lower()
    parts = [part for part in normalized.split("_") if part]
    matched_order_tokens = [part for part in parts if part in ORDER_PRESETS]
    if not matched_order_tokens:
        return normalized, None
    if len(set(matched_order_tokens)) > 1:
        raise ValueError(f"Conflicting order tokens in {experiment}: {matched_order_tokens}")
    order_name = matched_order_tokens[0]
    filtered_parts = [part for part in parts if part != order_name]
    if not filtered_parts:
        raise ValueError(f"Invalid experiment name `{experiment}`")
    return "_".join(filtered_parts), order_name


def _append_order_name(experiment: str, order_name: str | None) -> str:
    if order_name is None:
        return experiment
    return f"{experiment}_{order_name}"


def _normalize_cs_lora_payload(payload: str) -> str:
    return str(payload).strip().lower()


def _resolve_cs_lora_variant(experiment: str) -> MethodVariant:
    payload = _normalize_cs_lora_payload(experiment[len(CS_LORA_METHOD) :])
    if payload and not payload.startswith("_"):
        raise ValueError(
            "Invalid cs_lora experiment name. "
            "Expected cs_lora with optional unordered tokens such as _r200 _s128t16 _nodistill _disfid _qwenembedding"
        )
    payload = payload[1:] if payload.startswith("_") else ""
    tokens = [token for token in payload.split("_") if token]

    enable_stage1_distill = True
    distill_use_mse = True
    enable_stage2_specific = True
    enable_gate_stage = True
    replay_total_len: int | None = None
    shared_lora_r: int | None = None
    task_lora_r: int | None = None
    gate_eval_source = "shared_only"
    gate_source_explicit = False

    for token in tokens:
        if token == "nodistill":
            enable_stage1_distill = False
            continue
        if token == "disfid":
            distill_use_mse = False
            continue

        replay_match = re.fullmatch(r"r(\d+)", token)
        if replay_match is not None:
            parsed_replay_total_len = int(replay_match.group(1))
            if replay_total_len is not None and replay_total_len != parsed_replay_total_len:
                raise ValueError(f"Conflicting replay_total_len tokens in {experiment}")
            replay_total_len = parsed_replay_total_len
            continue

        lora_rank_match = re.fullmatch(r"s(\d+)t(\d+)", token)
        if lora_rank_match is not None:
            parsed_shared_lora_r = int(lora_rank_match.group(1))
            parsed_task_lora_r = int(lora_rank_match.group(2))
            if shared_lora_r is not None and shared_lora_r != parsed_shared_lora_r:
                raise ValueError(f"Conflicting shared_lora_r tokens in {experiment}")
            if task_lora_r is not None and task_lora_r != parsed_task_lora_r:
                raise ValueError(f"Conflicting task_lora_r tokens in {experiment}")
            shared_lora_r = parsed_shared_lora_r
            task_lora_r = parsed_task_lora_r
            continue

        if token in GATE_EVAL_SOURCE_ALIASES:
            parsed_gate_eval_source = GATE_EVAL_SOURCE_ALIASES[token]
            if gate_source_explicit and gate_eval_source != parsed_gate_eval_source:
                raise ValueError(f"Conflicting gate_eval_source tokens in {experiment}")
            gate_eval_source = parsed_gate_eval_source
            gate_source_explicit = True
            continue

        raise ValueError(f"Invalid cs_lora token `{token}` in {experiment}")

    train_tokens = []
    if replay_total_len is not None:
        train_tokens.append(f"r{replay_total_len}")
    if not enable_stage1_distill:
        train_tokens.append("nodistill")
    if not distill_use_mse:
        train_tokens.append("disfid")
    if shared_lora_r is not None or task_lora_r is not None:
        if shared_lora_r is None or task_lora_r is None:
            raise ValueError(f"Incomplete shared/task LoRA rank tokens in {experiment}")
        train_tokens.append(f"s{shared_lora_r}t{task_lora_r}")

    train_variant_name = CS_LORA_METHOD
    if train_tokens:
        train_variant_name = f"{train_variant_name}_{'_'.join(train_tokens)}"
    variant_name = _canonicalize_experiment_name(train_variant_name, gate_eval_source, gate_source_explicit)
    return MethodVariant(
        method="cs_lora",
        variant_name=variant_name,
        train_variant_name=train_variant_name,
        adapter_strategy="multi",
        freeze_prev_adapters=True,
        gate_eval_source=gate_eval_source,
        eval_only=gate_source_explicit and gate_eval_source != "shared_only",
        enable_stage1_distill=enable_stage1_distill,
        distill_use_mse=distill_use_mse,
        enable_stage2_specific=enable_stage2_specific,
        enable_gate_stage=enable_gate_stage,
        replay_total_len=replay_total_len,
        shared_lora_r=shared_lora_r,
        task_lora_r=task_lora_r,
    )


def is_gated_eval_bundle_done(base_out_dir: Path, method: str, include_oracle: bool, gate_eval_source: str, stage_idx: int) -> bool:
    required_dirs = build_gated_eval_bundle_dirs(
        base_out_dir=base_out_dir,
        method=method,
        include_oracle=include_oracle,
        gate_eval_source=gate_eval_source,
        stage_idx=stage_idx,
    )
    return all(is_eval_done(path) for path in required_dirs)


def should_run_full_test_eval_bundle(variant: MethodVariant) -> bool:
    normalized_variant = str(variant.variant_name).strip().lower()
    return normalized_variant in {"cs_lora", "cs_lora_lwf"}


def is_default_first_stage_gated_variant(variant: MethodVariant) -> bool:
    normalized_method = str(variant.method).strip().lower()
    normalized_variant = str(variant.variant_name).strip().lower()
    return (
        (normalized_method == "cs_lora" and normalized_variant == "cs_lora")
        or (normalized_method == "cs_lora_lwf" and normalized_variant == "cs_lora_lwf")
    )


def should_run_first_stage_shared_only_eval(variant: MethodVariant) -> bool:
    method = str(variant.method).strip().lower()
    if method == "cs_lora_lwf":
        return is_default_first_stage_gated_variant(variant)
    return (
        method == "cs_lora"
        and str(variant.gate_eval_source).strip().lower() == "shared_only"
        and is_default_first_stage_gated_variant(variant)
    )


def eval_variants_for_experiment(experiment: str) -> List[str] | None:
    variant = resolve_experiment_variant(experiment)
    method = str(variant.method).strip().lower()

    if method in KG_ONLY_EVAL_METHODS:
        return ["kg"]
    if method in {"cs_lora", "cs_lora_lwf"}:
        variants = ["shared_only", "oracle"]
    else:
        return None

    if method == "cs_lora":
        variants.append("top1")
        variants.append("softmax")
    if method in {"cs_lora", "cs_lora_lwf"}:
        variants.extend(AGGREGATE_EVAL_ROUTES)
        variants.extend(SCORE_SOFTMAX_EVAL_ROUTES)

    if not _has_order_token(variant.variant_name):
        for eval_route in reversed(kg_eval_routes_for_gated_bundle(variant.method, variant.gate_eval_source)):
            variants.insert(1, eval_route)
    return variants


def resolve_experiment_variant(experiment: str) -> MethodVariant:
    experiment = str(experiment).strip().lower()
    if "__" in experiment:
        raise ValueError(
            f"Unsupported experiment={experiment}. Experiment names must use single underscores only."
        )

    experiment_without_order, order_name = _split_order_suffix(experiment)
    base_experiment, gate_eval_source = _split_gate_eval_source_suffix(experiment_without_order)
    variant_name = _canonicalize_experiment_name(
        base_experiment,
        gate_eval_source,
        gate_source_explicit=base_experiment != experiment_without_order,
    )
    variant_name = _append_order_name(variant_name, order_name)
    train_datasets = ORDER_PRESETS.get(order_name)
    if base_experiment in {
        "single",
        "cl_single",
        "cl_er",
        "cl_multi",
        "cl_multi_o",
        "cl_multi_sd",
        "cl_singlemr_kg",
        "cl_singlemr_lwf_kg",
        "cl_mutimr_kg",
        "cs_lora_lwf",
        "joint_learning",
    }:
        actual_method = base_experiment
        adapter_strategy, freeze_prev_adapters = _method_adapter_policy(actual_method)
        return MethodVariant(
            method=actual_method,
            variant_name=variant_name,
            train_variant_name=_append_order_name(actual_method, order_name),
            train_datasets=train_datasets,
            order_name=order_name,
            adapter_strategy=adapter_strategy,
            freeze_prev_adapters=freeze_prev_adapters,
            gate_eval_source=gate_eval_source,
            eval_only=base_experiment != experiment_without_order and gate_eval_source != "shared_only",
            enable_gate_stage=base_experiment != "cs_lora_lwf",
            lambda_lwf=None,
            eval_route=None,
        )

    if experiment_without_order == CS_LORA_METHOD or experiment_without_order.startswith(f"{CS_LORA_METHOD}_"):
        variant = _resolve_cs_lora_variant(experiment_without_order)
        variant.variant_name = _append_order_name(variant.variant_name, order_name)
        variant.train_variant_name = _append_order_name(variant.train_variant_name, order_name)
        variant.train_datasets = train_datasets
        variant.order_name = order_name
        return variant

    raise ValueError(
        f"Unsupported experiment={experiment}. Expected one of {ALL_EXPREINCENS} or a flexible "
        "cs_lora variant such as cs_lora_r200_nodistill_s128t16_qwenembedding_order1"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run train/eval for the latest continual-IQA experiment settings.")
    parser.add_argument("--methods", nargs="+", default=RECOMMENDED_EXPERIMENTS)
    parser.add_argument("--train_datasets", nargs="+", default=DEFAULT_TRAIN_DATASETS)
    parser.add_argument("--test_datasets", nargs="+", default=DEFAULT_TEST_DATASETS)
    parser.add_argument(
        "--model_name_or_path",
        default="",
        help="Local Qwen-VL model path or Hugging Face model id. Must be set by the user.",
    )

    parser.add_argument("--skip_existing", dest="skip_existing", action="store_true", default=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    return parser.parse_args()


def _train_json_path(root_dir: Path, dataset_name: str) -> str:
    return str(root_dir / "data" / dataset_name / "train.json")


def _test_json_path(root_dir: Path, dataset_name: str) -> str:
    return str(root_dir / "data" / dataset_name / "test.json")


def _resolve_train_datasets(args: argparse.Namespace, variant: MethodVariant) -> List[str]:
    if variant.train_datasets is not None:
        return list(variant.train_datasets)
    return list(args.train_datasets)


def _build_train_args(
    py_exec: str,
    model_name_or_path: str,
    variant: MethodVariant,
    stage_idx: int,
    train_json: str,
    ckpt_dir: Path,
    current_task_distill_sources: str | None = None,
) -> List[str]:
    train_args = [
        py_exec,
        "train.py",
        "--use_lora",
        "--cl_task_idx",
        str(stage_idx),
        "--cl_method",
        variant.method,
        "--train_adapter",
        "true",
        "--adapter_strategy",
        variant.adapter_strategy,
        "--freeze_prev_adapters",
        str(bool(variant.freeze_prev_adapters)).lower(),
        "--output",
        str(ckpt_dir),
        "--train_json",
        train_json,
        "--model_name_or_path",
        model_name_or_path,
        "--enable_stage1_distill",
        str(bool(variant.enable_stage1_distill)).lower(),
        "--distill_use_mse",
        str(bool(variant.distill_use_mse)).lower(),
        "--enable_stage2_specific",
        str(bool(variant.enable_stage2_specific)).lower(),
        "--enable_gate_stage",
        str(bool(variant.enable_gate_stage)).lower(),
    ]
    if variant.lambda_lwf is not None:
        train_args.extend(["--lambda_lwf", str(float(variant.lambda_lwf))])
    if variant.replay_total_len is not None:
        train_args.extend(["--replay_total_len", str(int(variant.replay_total_len))])
    if variant.shared_lora_r is not None:
        train_args.extend(["--shared_lora_r", str(int(variant.shared_lora_r))])
    if variant.task_lora_r is not None:
        train_args.extend(["--task_lora_r", str(int(variant.task_lora_r))])
    if current_task_distill_sources:
        train_args.extend(["--current_task_distill_sources", str(current_task_distill_sources)])
    return train_args


def _build_eval_args(
    py_exec: str,
    model_name_or_path: str,
    variant: MethodVariant,
    stage_idx: int,
    ckpt_dir: Path,
    out_dir: Path,
    test_json: str,
) -> List[str]:
    eval_route = str(variant.eval_route).strip().lower() if variant.eval_route is not None else None
    kg_json_filename = KG_EVAL_ROUTE_FILENAMES.get(eval_route or "kg", "kg_probs.json")
    kg_json_path = Path(test_json).resolve().parent / kg_json_filename
    eval_args = [
        py_exec,
        "eval.py",
        "--use_lora",
        "--cl_task_idx",
        str(stage_idx),
        "--cl_method",
        variant.method,
        "--adapter_strategy",
        variant.adapter_strategy,
        "--freeze_prev_adapters",
        str(bool(variant.freeze_prev_adapters)).lower(),
        "--checkpoint",
        str(ckpt_dir),
        "--output",
        str(out_dir),
        "--test_json",
        test_json,
        "--model_name_or_path",
        model_name_or_path,
    ]
    if variant.lambda_lwf is not None:
        eval_args.extend(["--lambda_lwf", str(float(variant.lambda_lwf))])
    if variant.eval_route is not None:
        eval_args.extend(["--eval_route", str(variant.eval_route)])
    if eval_route in KG_EVAL_ROUTE_FILENAMES and (
        eval_route not in {"score_softmax"} or str(variant.method).strip().lower() == "cs_lora_lwf"
    ):
        eval_args.extend(["--kg_json", str(kg_json_path)])
    if uses_gated_eval_bundle(variant.method):
        eval_args.extend(["--gate_eval_source", variant.gate_eval_source])
    if variant.shared_lora_r is not None:
        eval_args.extend(["--shared_lora_r", str(int(variant.shared_lora_r))])
    if variant.task_lora_r is not None:
        eval_args.extend(["--task_lora_r", str(int(variant.task_lora_r))])
    return eval_args


def _run_eval_if_needed(
    *,
    args: argparse.Namespace,
    py_exec: str,
    root_dir: Path,
    variant: MethodVariant,
    stage_idx: int,
    ckpt_dir: Path,
    out_dir: Path,
    test_json: str,
    log_tag: str,
    log_message: str,
    extra_args: List[str] | None = None,
    create_out_dir: bool = True,
) -> None:
    if create_out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and is_eval_done(out_dir):
        print(f"[SKIP][{log_tag}] {log_message} outputs exist: {out_dir}")
        return

    eval_args = _build_eval_args(
        py_exec=py_exec,
        model_name_or_path=args.model_name_or_path,
        variant=variant,
        stage_idx=stage_idx,
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        test_json=test_json,
    )
    if extra_args:
        eval_args.extend(extra_args)
    print(f"[RUN][{log_tag}] {log_message}")
    run_cmd(eval_args, cwd=root_dir)


def _run_oracle_distill_eval(
    *,
    args: argparse.Namespace,
    py_exec: str,
    root_dir: Path,
    variant: MethodVariant,
    stage_idx: int,
    ckpt_dir: Path,
    out_dir: Path,
    test_json: str,
    oracle_task_idx: int,
    log_message: str,
) -> None:
    if out_dir.exists() and args.skip_existing and is_eval_done(out_dir):
        print(f"[SKIP][EVAL-DISTILL] {log_message} outputs exist: {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_args = _build_eval_args(
        py_exec=py_exec,
        model_name_or_path=args.model_name_or_path,
        variant=MethodVariant(
            method=variant.method,
            variant_name=variant.variant_name,
            train_variant_name=variant.train_variant_name,
            train_datasets=variant.train_datasets,
            order_name=variant.order_name,
            adapter_strategy=variant.adapter_strategy,
            freeze_prev_adapters=variant.freeze_prev_adapters,
            gate_eval_source=variant.gate_eval_source,
            eval_only=variant.eval_only,
            enable_stage1_distill=variant.enable_stage1_distill,
            distill_use_mse=variant.distill_use_mse,
            enable_stage2_specific=variant.enable_stage2_specific,
            enable_gate_stage=variant.enable_gate_stage,
            replay_total_len=variant.replay_total_len,
            shared_lora_r=variant.shared_lora_r,
            task_lora_r=variant.task_lora_r,
            lambda_lwf=variant.lambda_lwf,
            eval_route="oracle",
        ),
        stage_idx=stage_idx,
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        test_json=test_json,
    )
    eval_args.extend(["--oracle_task_idx", str(int(oracle_task_idx))])
    print(f"[RUN][EVAL-DISTILL] {log_message}")
    run_cmd(eval_args, cwd=root_dir)


def _run_joint_learning_variant(args: argparse.Namespace, py_exec: str, root_dir: Path, variant: MethodVariant):
    train_datasets = _resolve_train_datasets(args, variant)
    output_root = root_dir / "output" / variant.train_variant_name
    result_root = root_dir / "result" / variant.variant_name
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    joint_train_json = ";".join([_train_json_path(root_dir, ds) for ds in train_datasets])
    joint_ckpt_dir = output_root / "joint"
    joint_ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_args = _build_train_args(
        py_exec=py_exec,
        model_name_or_path=args.model_name_or_path,
        variant=variant,
        stage_idx=0,
        train_json=joint_train_json,
        ckpt_dir=joint_ckpt_dir,
    )

    if variant.eval_only:
        if not is_train_done(joint_ckpt_dir):
            raise FileNotFoundError(
                f"Eval-only variant={variant.variant_name} requires existing checkpoint: {joint_ckpt_dir / 'adapter'}"
            )
        print(f"[SKIP][TRAIN] eval-only variant={variant.variant_name} reuses checkpoint: {joint_ckpt_dir / 'adapter'}")
    elif args.skip_existing and is_train_done(joint_ckpt_dir):
        print(f"[SKIP][TRAIN] variant={variant.variant_name} checkpoint exists: {joint_ckpt_dir / 'adapter'}")
    else:
        print(f"[RUN][TRAIN] variant={variant.variant_name} joint learning")
        run_cmd(train_args, cwd=root_dir)

    for eval_dataset in args.test_datasets:
        test_json = _test_json_path(root_dir, eval_dataset)
        out_dir = result_root / "joint" / eval_dataset
        out_dir = _resolve_eval_output_dir(out_dir, variant.gate_eval_source, uses_gated_eval_bundle(variant.method))
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.skip_existing and is_eval_done(out_dir):
            print(f"[SKIP][EVAL] variant={variant.variant_name} test={eval_dataset} outputs exist: {out_dir}")
            continue

        eval_args = _build_eval_args(
            py_exec=py_exec,
            model_name_or_path=args.model_name_or_path,
            variant=variant,
            stage_idx=0,
            ckpt_dir=joint_ckpt_dir,
            out_dir=out_dir,
            test_json=test_json,
        )
        print(f"[RUN][EVAL] variant={variant.variant_name} test={eval_dataset}")
        run_cmd(eval_args, cwd=root_dir)


def _run_chain_variant(args: argparse.Namespace, py_exec: str, root_dir: Path, variant: MethodVariant):
    train_datasets = _resolve_train_datasets(args, variant)
    output_root = root_dir / "output" / variant.train_variant_name
    result_root = root_dir / "result" / variant.variant_name
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    replay_sources_cache: List[str] = []
    chain_mode = variant.method != "single"
    supports_replay = variant.method in BASE_REPLAY_METHODS
    reuse_final_cl_mutimr_kg = (
        str(variant.method).strip().lower() == "cl_mutimr_kg"
        and variant.order_name is not None
    )
    final_cl_mutimr_kg_ckpt_dir = root_dir / "output" / "cl_mutimr_kg" / DEFAULT_TRAIN_DATASETS[-1]
    final_cl_mutimr_kg_stage_idx = len(DEFAULT_TRAIN_DATASETS) - 1

    print(f"[INFO] Running variant={variant.variant_name} chain_mode={chain_mode} supports_replay={supports_replay}")

    for stage, train_dataset in enumerate(train_datasets):
        stage_idx = stage if chain_mode else 0

        train_json = _train_json_path(root_dir, train_dataset)
        ckpt_dir = output_root / train_dataset
        if reuse_final_cl_mutimr_kg:
            ckpt_dir = final_cl_mutimr_kg_ckpt_dir
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        current_task_distill_sources: List[str] = []

        if reuse_final_cl_mutimr_kg:
            if not is_train_done(ckpt_dir):
                raise FileNotFoundError(
                    f"Ordered cl_mutimr_kg eval requires final order1 checkpoint: {ckpt_dir / 'adapter'}"
                )
            print(
                f"[SKIP][TRAIN] variant={variant.variant_name} stage={stage} dataset={train_dataset} "
                f"reuses final order1 checkpoint: {ckpt_dir / 'adapter'}"
            )
        elif variant.eval_only:
            if not is_train_done(ckpt_dir):
                raise FileNotFoundError(
                    f"Eval-only variant={variant.variant_name} requires existing checkpoint: {ckpt_dir / 'adapter'}"
                )
            print(
                f"[SKIP][TRAIN] eval-only variant={variant.variant_name} stage={stage} "
                f"reuses checkpoint: {ckpt_dir / 'adapter'}"
            )
        elif not reuse_final_cl_mutimr_kg:
            if chain_mode and stage > 0 and str(variant.method).strip().lower() == "cs_lora_lwf":
                for hist_task_idx, hist_dataset in enumerate(train_datasets[:stage]):
                    distill_json = ckpt_dir / f"{hist_dataset}_on_{train_dataset}_train.json"
                    if not distill_json.is_file():
                        raise FileNotFoundError(
                            f"Missing offline distill source for variant={variant.variant_name} "
                            f"train={train_dataset} hist={hist_dataset}: {distill_json}"
                        )
                    current_task_distill_sources.append(str(distill_json))

            train_args = _build_train_args(
                py_exec=py_exec,
                model_name_or_path=args.model_name_or_path,
                variant=variant,
                stage_idx=stage_idx,
                train_json=train_json,
                ckpt_dir=ckpt_dir,
                current_task_distill_sources=";".join(current_task_distill_sources) if current_task_distill_sources else None,
            )

            if chain_mode and stage > 0:
                prev_dataset = train_datasets[stage - 1]
                prev_ckpt = output_root / prev_dataset
                train_args.extend(["--checkpoint", str(prev_ckpt)])

                if supports_replay and replay_sources_cache:
                    replay_sources = ";".join(replay_sources_cache)
                    train_args.extend(["--replay_sources", replay_sources])
                    print(f"[INFO][TRAIN] variant={variant.variant_name} stage={stage} replay_sources={replay_sources}")
                elif supports_replay:
                    print(
                        f"[WARN][TRAIN] variant={variant.variant_name} stage={stage} replay enabled but no replay sources; "
                        "fallback to current-task-only"
                    )

        if reuse_final_cl_mutimr_kg:
            pass
        elif not variant.eval_only and args.skip_existing and is_train_done(ckpt_dir):
            print(
                f"[SKIP][TRAIN] variant={variant.variant_name} stage={stage} dataset={train_dataset} "
                f"checkpoint exists: {ckpt_dir / 'adapter'}"
            )
        elif not variant.eval_only:
            print(f"[RUN][TRAIN] variant={variant.variant_name} stage={stage} dataset={train_dataset}")
            run_cmd(train_args, cwd=root_dir)

        if not variant.eval_only and str(variant.method).strip().lower() == "cs_lora_lwf":
            for future_stage, future_dataset in enumerate(train_datasets[stage + 1 :], start=stage + 1):
                future_train_json = _train_json_path(root_dir, future_dataset)
                distill_variant_root = result_root / train_dataset
                oracle_out_dir = distill_variant_root / f"{train_dataset}_on_{future_dataset}_train"
                _run_oracle_distill_eval(
                    args=args,
                    py_exec=py_exec,
                    root_dir=root_dir,
                    variant=variant,
                    stage_idx=stage_idx,
                    ckpt_dir=ckpt_dir,
                    out_dir=oracle_out_dir,
                    test_json=future_train_json,
                    log_message=(
                        f"variant={variant.variant_name} train={train_dataset} "
                        f"future_train={future_dataset} oracle_task={stage_idx}"
                    ),
                    oracle_task_idx=stage_idx,
                )
                pred_json = oracle_out_dir / "eval_test_predictions.json"
                future_ckpt_dir = output_root / future_dataset
                future_ckpt_dir.mkdir(parents=True, exist_ok=True)
                distill_json = future_ckpt_dir / f"{train_dataset}_on_{future_dataset}_train.json"
                _build_current_task_distill_source_json_from_eval(
                    pred_json=pred_json,
                    source_json=Path(future_train_json),
                    output_json=distill_json,
                    task_idx=stage_idx,
                    source_name=future_dataset,
                )

        for eval_dataset in args.test_datasets:
            test_json = _test_json_path(root_dir, eval_dataset)
            out_dir = result_root / train_dataset / eval_dataset
            out_dir = _resolve_eval_output_dir(out_dir, variant.gate_eval_source, uses_gated_eval_bundle(variant.method))
            if str(variant.method).strip().lower() in KG_ONLY_EVAL_METHODS:
                eval_route = "kg"
                _run_eval_if_needed(
                    args=args,
                    py_exec=py_exec,
                    root_dir=root_dir,
                    variant=_variant_with_eval_route(variant, eval_route),
                    stage_idx=stage_idx,
                    ckpt_dir=ckpt_dir,
                    out_dir=Path(f"{out_dir}__{eval_route}"),
                    test_json=test_json,
                    log_tag="EVAL-KG",
                    log_message=(
                        f"variant={variant.variant_name} train={train_dataset} "
                        f"test={eval_dataset} route={eval_route}"
                    ),
                )
                continue
            if uses_kg_eval(variant.method):
                if stage_idx == 0:
                    eval_route = "average"
                    _run_eval_if_needed(
                        args=args,
                        py_exec=py_exec,
                        root_dir=root_dir,
                        variant=_variant_with_eval_route(variant, eval_route),
                        stage_idx=stage_idx,
                        ckpt_dir=ckpt_dir,
                        out_dir=Path(f"{out_dir}__{eval_route}"),
                        test_json=test_json,
                        log_tag="EVAL",
                        log_message=(
                            f"variant={variant.variant_name} train={train_dataset} "
                            f"test={eval_dataset} route={eval_route} (stage-1 KG fallback)"
                        ),
                    )
                    continue
                eval_routes = list(kg_eval_routes_for_variant(variant))
                if str(variant.method).strip().lower() == "cl_singlemr_kg":
                    eval_routes.extend(AGGREGATE_EVAL_ROUTES)
                kg_extra_args: List[str] = []
                kg_eval_stage_idx = stage_idx
                if reuse_final_cl_mutimr_kg:
                    kg_eval_stage_idx = final_cl_mutimr_kg_stage_idx
                    kg_extra_args.extend(["--kg_target_task_order", ",".join(train_datasets[: stage + 1])])
                for eval_route in eval_routes:
                    route_variant = MethodVariant(
                        method=variant.method,
                        variant_name=variant.variant_name,
                        train_variant_name=variant.train_variant_name,
                        train_datasets=variant.train_datasets,
                        order_name=variant.order_name,
                        adapter_strategy=variant.adapter_strategy,
                        freeze_prev_adapters=variant.freeze_prev_adapters,
                        gate_eval_source=variant.gate_eval_source,
                        eval_only=variant.eval_only,
                        enable_stage1_distill=variant.enable_stage1_distill,
                        distill_use_mse=variant.distill_use_mse,
                        enable_stage2_specific=variant.enable_stage2_specific,
                        enable_gate_stage=variant.enable_gate_stage,
                        replay_total_len=variant.replay_total_len,
                        shared_lora_r=variant.shared_lora_r,
                        task_lora_r=variant.task_lora_r,
                        lambda_lwf=variant.lambda_lwf,
                        eval_route=eval_route,
                    )
                    _run_eval_if_needed(
                        args=args,
                        py_exec=py_exec,
                        root_dir=root_dir,
                        variant=route_variant,
                        stage_idx=kg_eval_stage_idx,
                        ckpt_dir=ckpt_dir,
                        out_dir=Path(f"{out_dir}__{eval_route}"),
                        test_json=test_json,
                        log_tag="EVAL-KG",
                        log_message=(
                            f"variant={variant.variant_name} train={train_dataset} "
                            f"test={eval_dataset} route={eval_route}"
                        ),
                        extra_args=kg_extra_args,
                    )
                continue
            is_gate_softmax_method = str(variant.method).strip().lower() in {"cs_lora", "cs_lora_lwf"}
            is_first_gate_stage = is_gate_softmax_method and stage_idx == 0
            run_full_bundle = (
                variant.eval_route is None
                and should_run_gated_eval_bundle(variant.method, stage_idx)
                and should_run_full_test_eval_bundle(variant)
            )
            if is_first_gate_stage:
                if should_run_first_stage_shared_only_eval(variant):
                    _run_eval_if_needed(
                        args=args,
                        py_exec=py_exec,
                        root_dir=root_dir,
                        variant=variant,
                        stage_idx=stage_idx,
                        ckpt_dir=ckpt_dir,
                        out_dir=Path(f"{out_dir}__shared_only"),
                        test_json=test_json,
                        log_tag="EVAL",
                        log_message=f"variant={variant.variant_name} train={train_dataset} test={eval_dataset} route=shared_only",
                        extra_args=["--eval_route", "shared_only"],
                    )
                if str(variant.method).strip().lower() in {"cs_lora", "cs_lora_lwf"}:
                    for eval_route in AGGREGATE_EVAL_ROUTES:
                        _run_eval_if_needed(
                            args=args,
                            py_exec=py_exec,
                            root_dir=root_dir,
                            variant=_variant_with_eval_route(variant, eval_route),
                            stage_idx=stage_idx,
                            ckpt_dir=ckpt_dir,
                            out_dir=Path(f"{out_dir}__{eval_route}"),
                            test_json=test_json,
                            log_tag="EVAL",
                            log_message=(
                                f"variant={variant.variant_name} train={train_dataset} "
                                f"test={eval_dataset} route={eval_route}"
                            ),
                        )
                _run_eval_if_needed(
                    args=args,
                    py_exec=py_exec,
                    root_dir=root_dir,
                    variant=variant,
                    stage_idx=stage_idx,
                    ckpt_dir=ckpt_dir,
                    out_dir=Path(f"{out_dir}__oracle"),
                    test_json=test_json,
                    log_tag="EVAL",
                    log_message=f"variant={variant.variant_name} train={train_dataset} test={eval_dataset} route=oracle",
                    extra_args=["--eval_route", "oracle", "--oracle_task_idx", "0"],
                )
            elif run_full_bundle:
                oracle_task_idx = None
                include_oracle = eval_dataset in train_datasets[: stage + 1]
                if include_oracle:
                    oracle_task_idx = train_datasets.index(eval_dataset)

                if args.skip_existing and is_gated_eval_bundle_done(
                    base_out_dir=out_dir,
                    method=variant.method,
                    include_oracle=include_oracle,
                    gate_eval_source=variant.gate_eval_source,
                    stage_idx=stage_idx,
                ):
                    print(
                        f"[SKIP][EVAL-BUNDLE] variant={variant.variant_name} train={train_dataset} "
                        f"test={eval_dataset} bundle outputs exist"
                    )
                else:
                    extra_args: List[str] = []
                    if oracle_task_idx is not None:
                        extra_args.extend(["--oracle_task_idx", str(oracle_task_idx)])
                    _run_eval_if_needed(
                        args=argparse.Namespace(skip_existing=False),
                        py_exec=py_exec,
                        root_dir=root_dir,
                        variant=variant,
                        stage_idx=stage_idx,
                        ckpt_dir=ckpt_dir,
                        out_dir=out_dir,
                        test_json=test_json,
                        log_tag="EVAL-BUNDLE",
                        log_message=f"variant={variant.variant_name} train={train_dataset} test={eval_dataset}",
                        extra_args=extra_args,
                        create_out_dir=False,
                    )
            else:
                extra_eval_args: List[str] = []
                if (
                    variant.eval_route is None
                    and str(variant.method).strip().lower() == "cs_lora"
                    and int(stage_idx) > 0
                    and should_run_gated_eval_bundle(variant.method, stage_idx)
                ):
                    extra_eval_args.extend(["--eval_route", "softmax"])
                elif (
                    variant.eval_route is None
                    and uses_gated_eval_bundle(variant.method)
                    and should_run_gated_eval_bundle(variant.method, stage_idx)
                ):
                    extra_eval_args.extend(["--eval_route", "shared_only"])
                _run_eval_if_needed(
                    args=args,
                    py_exec=py_exec,
                    root_dir=root_dir,
                    variant=variant,
                    stage_idx=stage_idx,
                    ckpt_dir=ckpt_dir,
                    out_dir=out_dir,
                    test_json=test_json,
                    log_tag="EVAL",
                    log_message=f"variant={variant.variant_name} train={train_dataset} test={eval_dataset}",
                    extra_args=extra_eval_args,
                )

        if reuse_final_cl_mutimr_kg:
            print(
                f"[SKIP][EVAL-TRAIN] variant={variant.variant_name} train={train_dataset} "
                "reuses final order1 checkpoint and only runs KG test eval"
            )
            continue

        if variant.eval_only:
            print(
                f"[SKIP][EVAL-TRAIN] eval-only variant={variant.variant_name} train={train_dataset} "
                "does not rebuild replay/self-train outputs"
            )
            continue

        if uses_kg_eval(variant.method):
            print(
                f"[SKIP][EVAL-TRAIN] variant={variant.variant_name} train={train_dataset} "
                "KG eval does not require self-train split"
            )
        else:
            self_train_json = _train_json_path(root_dir, train_dataset)
            self_train_out_dir = result_root / train_dataset / f"{train_dataset}_train"
            self_train_out_dir = _resolve_eval_output_dir(
                self_train_out_dir,
                variant.gate_eval_source,
                uses_gated_eval_bundle(variant.method),
            )
            self_train_skip_dir = self_train_out_dir
            self_train_extra_args: List[str] = []
            if str(variant.method).strip().lower() == "cs_lora" and stage_idx == 0:
                self_train_out_dir = Path(f"{self_train_out_dir}__oracle")
                self_train_skip_dir = self_train_out_dir
                self_train_extra_args.extend(["--eval_route", "oracle", "--oracle_task_idx", "0"])
            elif variant.eval_route is None and should_run_gated_eval_bundle(variant.method, stage_idx):
                self_train_extra_args.extend(["--eval_route", "oracle", "--oracle_task_idx", str(stage_idx)])
            else:
                self_train_out_dir.mkdir(parents=True, exist_ok=True)

            if args.skip_existing and is_eval_done(self_train_skip_dir):
                print(
                    f"[SKIP][EVAL-TRAIN] variant={variant.variant_name} train={train_dataset} "
                    f"split=train outputs exist: {self_train_skip_dir}"
                )
            else:
                self_eval_args = _build_eval_args(
                    py_exec=py_exec,
                    model_name_or_path=args.model_name_or_path,
                    variant=variant,
                    stage_idx=stage_idx,
                    ckpt_dir=ckpt_dir,
                    out_dir=self_train_out_dir,
                    test_json=self_train_json,
                )
                if self_train_extra_args:
                    self_eval_args.extend(self_train_extra_args)
                print(f"[RUN][EVAL-TRAIN] variant={variant.variant_name} train={train_dataset} split=train")
                run_cmd(self_eval_args, cwd=root_dir)

        if supports_replay:
            self_train_pred_json = self_train_skip_dir / "eval_test_predictions.json"
            current_replay_source_json = ckpt_dir / "current_replay_source.json"
            if self_train_pred_json.is_file() and Path(self_train_json).is_file():
                _build_replay_source_json_from_eval(
                    pred_json=self_train_pred_json,
                    source_json=Path(self_train_json),
                    output_json=current_replay_source_json,
                    task_idx=stage_idx,
                    source_name=train_dataset,
                )
                shrunk_replay_buffer_json = ckpt_dir / "replay_buffer_train.json"
                next_replay_sources_cache: List[str] = []
                if shrunk_replay_buffer_json.is_file():
                    next_replay_sources_cache.append(str(shrunk_replay_buffer_json))
                next_replay_sources_cache.append(str(current_replay_source_json))
                replay_sources_cache = next_replay_sources_cache
                print(
                    f"[INFO][REPLAY-CACHE] variant={variant.variant_name} "
                    f"next_sources={';'.join(replay_sources_cache)}"
                )
            else:
                print(f"[WARN][REPLAY-CACHE] variant={variant.variant_name} missing self-train eval output for {train_dataset}")

def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent
    py_exec = sys.executable

    selected_variants: List[MethodVariant] = []
    for method in args.methods:
        selected_variants.append(resolve_experiment_variant(method))

    print(f"[PLAN] Selected experiments={args.methods}")
    print(f"[PLAN] Variants={len(selected_variants)}")
    for variant in selected_variants:
        train_datasets = _resolve_train_datasets(args, variant)
        print(
            f"  - {variant.variant_name}: method={variant.method}, "
            f"train_variant_name={variant.train_variant_name}, "
            f"train_datasets={train_datasets}, "
            f"adapter_strategy={variant.adapter_strategy}, "
            f"freeze_prev_adapters={variant.freeze_prev_adapters}, "
            f"eval_only={variant.eval_only}, "
            f"gate_eval_source={variant.gate_eval_source}"
        )

    for variant in selected_variants:
        if variant.method == "joint_learning":
            _run_joint_learning_variant(args=args, py_exec=py_exec, root_dir=root_dir, variant=variant)
        else:
            _run_chain_variant(args=args, py_exec=py_exec, root_dir=root_dir, variant=variant)
        print(f"[DONE] variant={variant.variant_name} train + eval finished.")


if __name__ == "__main__":
    main()
