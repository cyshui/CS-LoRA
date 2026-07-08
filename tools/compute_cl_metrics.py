#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


DEFAULT_TASK_ORDER = ["koniq", "kadid", "pipal", "agiqa"]
ORDER_PRESETS = {
    "order1": ["koniq", "kadid", "pipal", "agiqa"],
    "order2": ["koniq", "pipal", "kadid", "agiqa"],
    "order3": ["kadid", "koniq", "pipal", "agiqa"],
    "order4": ["kadid", "pipal", "agiqa", "koniq"],
    "order5": ["agiqa", "pipal", "kadid", "koniq"],
    "order6": ["pipal", "agiqa", "koniq", "kadid"],
}
DEFAULT_TEST_DATASETS = ["koniq", "kadid", "pipal", "agiqa", "aigiqa20k", "livew", "spaq", "tid2013", "bid", "csiq"]
DEFAULT_RESULT_ROOT = Path(__file__).resolve().parent / "result"
DEFAULT_EVAL_MODE = "shared_only"
TEST_DIR_CANDIDATES = {
    "koniq": ["koniq"],
    "kadid": ["kadid"],
    "livew": ["livew", "clive"],
    "pipal": ["pipal"],
    "spaq": ["spaq"],
    "flive": ["flive"],
    "agiqa": ["agiqa"],
    "aigiqa20k": ["aigiqa20k"],
    "tid2013": ["tid2013"],
    "bid": ["bid"],
    "csiq": ["csiq"],
}
MODE_SUFFIXES = {
    "kg": ["__kg", "_kg"],
    "average": ["__average", "_average"],
    "sum": ["__sum", "_sum"],
    "shared_only": ["__shared_only", "_shared_only", ""],
    "top1": ["__top1", "_top1"],
    "softmax": ["__softmax", "_softmax"],
    "score_softmax": ["__score_softmax", "_score_softmax"],
    "i_score_softmax": ["__i_score_softmax", "_i_score_softmax"],
    "d_score_softmax": ["__d_score_softmax", "_d_score_softmax"],
    "momentum_softmax": ["__momentum_softmax", "_momentum_softmax"],
    "oracle": ["__oracle", "_oracle"],
}
MODE_ALIASES = {
    "": "shared_only",
    "default": "shared_only",
    "gate_kg": "kg",
    "momentum": "momentum_softmax",
}
GATE_EVAL_SOURCE_ALIASES = {
    "qwenembedding": "qwen3_vl_embedding_2b",
    "sharedonly": "shared_only",
    "nolora": "no_lora",
    "scnn": "scnn",
}


def split_order_suffix(experiment: str) -> Tuple[str, Optional[str]]:
    normalized = str(experiment).strip().lower()
    parts = [part for part in normalized.split("_") if part]
    matched_order_tokens = [part for part in parts if part in ORDER_PRESETS]
    if not matched_order_tokens:
        return normalized, None
    if len(set(matched_order_tokens)) > 1:
        raise ValueError(f"Conflicting order tokens in experiment name: {experiment}")
    order_name = matched_order_tokens[0]
    filtered_parts = [part for part in parts if part != order_name]
    if not filtered_parts:
        raise ValueError(f"Invalid experiment name: {experiment}")
    return "_".join(filtered_parts), order_name


def split_gate_eval_source_suffix(experiment: str) -> Tuple[str, str]:
    normalized = str(experiment).strip().lower()
    for source_name in sorted(GATE_EVAL_SOURCE_ALIASES, key=len, reverse=True):
        suffix = f"_{source_name}"
        if normalized.endswith(suffix):
            base_experiment = normalized[: -len(suffix)]
            if not base_experiment:
                raise ValueError(f"Invalid experiment name: {experiment}")
            return base_experiment, GATE_EVAL_SOURCE_ALIASES[source_name]
    return normalized, "no_lora"


def normalize_eval_mode(eval_mode: Optional[str]) -> str:
    mode_key = (eval_mode or DEFAULT_EVAL_MODE).strip()
    return MODE_ALIASES.get(mode_key, mode_key)


def iter_test_candidates(test_name: str) -> List[str]:
    return list(TEST_DIR_CANDIDATES.get(test_name, [test_name]))


def find_child_dir(train_dir: Path, test_name: str, eval_mode: str = DEFAULT_EVAL_MODE) -> Optional[Path]:
    mode_key = normalize_eval_mode(eval_mode)
    suffixes = MODE_SUFFIXES.get(mode_key, [f"__{mode_key}", f"_{mode_key}", ""])

    for candidate in iter_test_candidates(test_name):
        for suffix in suffixes:
            path = train_dir / f"{candidate}{suffix}"
            if path.is_dir():
                return path
    return None


def find_default_child_dir(train_dir: Path, test_name: str) -> Optional[Path]:
    for candidate in iter_test_candidates(test_name):
        path = train_dir / candidate
        if path.is_dir():
            return path
    return None


def default_eval_mode_for_result_dir(exp_dir: Path) -> str:
    detected_mode = detect_default_eval_mode_from_metrics(exp_dir)
    if detected_mode is not None:
        return detected_mode
    exp_name = str(exp_dir.name).strip().lower()
    exp_without_order, _ = split_order_suffix(exp_name)
    _, gate_eval_source = split_gate_eval_source_suffix(exp_without_order)
    if exp_name.startswith("cs_lora") and gate_eval_source in {"qwen3_vl_embedding_2b", "scnn"}:
        return "softmax"
    return "shared_only"


def detect_default_eval_mode_from_metrics(exp_dir: Path) -> Optional[str]:
    supported_modes = set(MODE_SUFFIXES)
    for train_dir in sorted((path for path in exp_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
        for child in sorted((path for path in train_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
            if not is_default_eval_entry_name(child.name, DEFAULT_TASK_ORDER):
                continue
            metrics_path = child / "eval_test_metrics.json"
            if not metrics_path.is_file():
                continue
            try:
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            mode = normalize_eval_mode(str(data.get("eval_route", "")).strip().lower())
            if mode in supported_modes:
                return mode
    return None


def should_use_oracle_fallback(exp_dir: Path, train_name: str, first_train_name: str, eval_mode: str) -> bool:
    if train_name != first_train_name:
        return False
    return normalize_eval_mode(eval_mode) in {
        "kg",
        "i_kg",
        "d_kg",
        "scnn_kg",
        "qwen_eb_kg",
        "top1",
        "softmax",
        "score_softmax",
        "i_score_softmax",
        "d_score_softmax",
        "momentum_softmax",
    }


def should_use_average_fallback(train_name: str, first_train_name: str, eval_mode: str) -> bool:
    if train_name != first_train_name:
        return False
    return normalize_eval_mode(eval_mode) in {
        "kg",
        "i_kg",
        "d_kg",
        "scnn_kg",
        "qwen_eb_kg",
        "score_softmax",
        "i_score_softmax",
        "d_score_softmax",
    }


def read_metric(metrics_path: Path, metric_key: str) -> float:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    score = data.get(metric_key)
    if not isinstance(score, (int, float)):
        raise ValueError(f"Invalid or missing '{metric_key}' in {metrics_path}")
    return float(score)


def read_prediction_vector(predictions_path: Path) -> np.ndarray:
    records = json.loads(predictions_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Prediction file is not a list: {predictions_path}")

    indexed: List[Tuple[int, float]] = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"Prediction row is not an object: {predictions_path}")
        index = row.get("index")
        pred = row.get("pred")
        if not isinstance(index, int) or not isinstance(pred, (int, float)):
            raise ValueError(f"Prediction row missing index/pred: {predictions_path}")
        indexed.append((index, float(pred)))

    indexed.sort(key=lambda item: item[0])
    return np.array([pred for _, pred in indexed], dtype=np.float64)


def has_eval_outputs(eval_dir: Path) -> bool:
    return (eval_dir / "eval_test_metrics.json").is_file() and (eval_dir / "eval_test_predictions.json").is_file()


def is_usable_task_eval_dir(eval_dir: Optional[Path]) -> bool:
    return eval_dir is not None and has_eval_outputs(eval_dir)


def is_train_eval_entry_suffix(suffix: str) -> bool:
    return (
        suffix == "train"
        or suffix.startswith("train_")
        or suffix.startswith("train__")
        or suffix.startswith("on_")
        or "_train" in suffix
    )


def parse_eval_entry_name(entry_name: str, task_order: Sequence[str]) -> Optional[Tuple[str, str]]:
    candidates: Set[str] = set()
    for task_name in task_order:
        candidates.update(iter_test_candidates(task_name))

    for base in sorted(candidates, key=len, reverse=True):
        if entry_name == base:
            return base, "shared_only"
        if entry_name == f"{base}_train":
            return None
        if entry_name.startswith(f"{base}__"):
            return base, normalize_eval_mode(entry_name[len(base) + 2 :])
        if entry_name.startswith(f"{base}_"):
            suffix = entry_name[len(base) + 1 :]
            if is_train_eval_entry_suffix(suffix):
                return None
            if suffix:
                return base, normalize_eval_mode(suffix)
    return None


def is_default_eval_entry_name(entry_name: str, task_order: Sequence[str]) -> bool:
    candidates: Set[str] = set()
    for task_name in task_order:
        candidates.update(iter_test_candidates(task_name))
    return entry_name in candidates


def scan_eval_mode_layout(exp_dir: Path, task_order: Sequence[str]) -> Tuple[Set[str], bool]:
    train_sequence = discover_train_sequence(exp_dir, task_order)
    explicit_modes_by_stage: List[Set[str]] = []
    has_default_eval_dir = False
    ignore_first_stage_explicit_modes = len(train_sequence) > 1

    for train_index, train_name in enumerate(train_sequence):
        train_dir = exp_dir / train_name
        if not train_dir.is_dir():
            continue
        stage_explicit_modes: Set[str] = set()
        for child in train_dir.iterdir():
            if not child.is_dir() or not has_eval_outputs(child):
                continue
            parsed = parse_eval_entry_name(child.name, task_order)
            if parsed is None:
                continue
            _, mode = parsed
            if is_default_eval_entry_name(child.name, task_order):
                has_default_eval_dir = True
            elif not (ignore_first_stage_explicit_modes and train_index == 0):
                stage_explicit_modes.add(mode)
        if not (ignore_first_stage_explicit_modes and train_index == 0):
            explicit_modes_by_stage.append(stage_explicit_modes)

    explicit_modes = (
        set.intersection(*explicit_modes_by_stage)
        if explicit_modes_by_stage
        else set()
    )
    return explicit_modes, has_default_eval_dir


def is_default_softmax_only_result_dir(exp_dir: Path, task_order: Sequence[str]) -> bool:
    exp_without_order, _ = split_order_suffix(exp_dir.name)
    base_exp, _ = split_gate_eval_source_suffix(exp_without_order)
    if not base_exp.startswith("cs_lora"):
        return False
    explicit_modes, has_default_eval_dir = scan_eval_mode_layout(exp_dir, task_order)
    return has_default_eval_dir and explicit_modes <= {"oracle", "shared_only", "softmax"}


def discover_train_sequence(exp_dir: Path, task_order: Sequence[str]) -> List[str]:
    present_tasks = [task_name for task_name in task_order if (exp_dir / task_name).is_dir()]
    if present_tasks:
        return present_tasks
    if (exp_dir / "joint").is_dir():
        return ["joint"]
    return []


def is_joint_experiment(train_sequence: Sequence[str]) -> bool:
    return list(train_sequence) == ["joint"]


def discover_eval_modes(exp_dir: Path, task_order: Sequence[str]) -> List[str]:
    train_sequence = discover_train_sequence(exp_dir, task_order)
    if is_joint_experiment(train_sequence):
        return ["shared_only"]

    explicit_modes, has_default_eval_dir = scan_eval_mode_layout(exp_dir, task_order)
    if is_default_softmax_only_result_dir(exp_dir, task_order):
        return [default_eval_mode_for_result_dir(exp_dir)]

    modes: Set[str] = set(explicit_modes)
    if has_default_eval_dir:
        modes.add(default_eval_mode_for_result_dir(exp_dir))
    return sorted(modes)


def discover_experiments(result_root: Path) -> List[Path]:
    return sorted([path for path in result_root.iterdir() if path.is_dir()], key=lambda path: path.name)


def build_display_method_name(exp_name: str, eval_mode: str, available_modes: Sequence[str]) -> str:
    normalized_modes = sorted({normalize_eval_mode(mode) for mode in available_modes})
    normalized_eval_mode = normalize_eval_mode(eval_mode)
    if exp_name.startswith("cs_lora"):
        return f"{exp_name}[{normalized_eval_mode}]"
    if len(normalized_modes) <= 1:
        return exp_name
    return f"{exp_name}[{normalized_eval_mode}]"


def resolve_task_order(
    exp_name: str,
    cli_tasks: Optional[Sequence[str]] = None,
    cli_order_name: Optional[str] = None,
) -> List[str]:
    if cli_tasks:
        return list(cli_tasks)
    if cli_order_name:
        return list(ORDER_PRESETS[cli_order_name])

    _, order_name = split_order_suffix(exp_name)
    if order_name:
        return list(ORDER_PRESETS[order_name])
    return list(DEFAULT_TASK_ORDER)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = avg_rank
        start = end

    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denom = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denom == 0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denom)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape != y.shape:
        raise ValueError(f"Prediction length mismatch: {x.shape} vs {y.shape}")
    score = pearson_corr(average_ranks(x), average_ranks(y))
    if np.isnan(score):
        raise ValueError("Spearman correlation returned NaN")
    return float(score)


def unified_metric(matrix: np.ndarray, mode: int) -> Tuple[float, List[float], float, List[float]]:
    t_count = matrix.shape[0]
    metric_t: List[float] = []
    avg_srcc_t: List[float] = []
    total = 0.0

    for t in range(t_count):
        if mode == 0:
            metric = 1.0 if t == 0 else float(np.mean(matrix[t, :t]))
        else:
            metric = float(matrix[t, t])
        metric_t.append(metric)
        total += metric

    for t in range(t_count):
        avg_srcc_t.append(float(np.mean(matrix[t, : t + 1])))

    mean_metric = total / t_count
    avg_srcc = float(np.mean(avg_srcc_t))
    return mean_metric, metric_t, avg_srcc, avg_srcc_t


def collect_task_data(
    result_dir: Path, train_sequence: Sequence[str], eval_mode: str = DEFAULT_EVAL_MODE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_sequence = list(train_sequence)
    size = len(train_sequence)
    srcc_matrix = np.zeros((size, size), dtype=np.float64)
    plcc_matrix = np.zeros((size, size), dtype=np.float64)
    stability_matrix = np.ones((size, size), dtype=np.float64)
    predictions: Dict[Tuple[str, str], np.ndarray] = {}

    for t, train_name in enumerate(train_sequence):
        train_dir = result_dir / train_name
        if not train_dir.is_dir():
            raise FileNotFoundError(f"Train directory not found: {train_dir}")

        for k in range(t + 1):
            test_name = train_sequence[k]
            if t == 0 and k == 0 and should_use_average_fallback(
                train_name, train_sequence[0], eval_mode
            ):
                test_dir = find_child_dir(train_dir, test_name, "average")
            else:
                test_dir = find_child_dir(train_dir, test_name, eval_mode)
            if not is_usable_task_eval_dir(test_dir):
                test_dir = find_child_dir(train_dir, test_name, eval_mode)
            if not is_usable_task_eval_dir(test_dir) and normalize_eval_mode(eval_mode) == default_eval_mode_for_result_dir(result_dir):
                test_dir = find_default_child_dir(train_dir, test_name)
            # KG routes are undefined for a single task, so use the equivalent
            # aggregate result for the first matrix cell.
            if not is_usable_task_eval_dir(test_dir) and t == 0 and k == 0:
                if should_use_average_fallback(train_name, train_sequence[0], eval_mode):
                    test_dir = find_child_dir(train_dir, test_name, "average")
                if not is_usable_task_eval_dir(test_dir) and should_use_oracle_fallback(
                    result_dir, train_name, train_sequence[0], eval_mode
                ):
                    test_dir = find_child_dir(train_dir, test_name, "oracle")
                if not is_usable_task_eval_dir(test_dir) and normalize_eval_mode(eval_mode) != "shared_only":
                    test_dir = find_child_dir(train_dir, test_name, "shared_only")
                if not is_usable_task_eval_dir(test_dir) and normalize_eval_mode(eval_mode) == default_eval_mode_for_result_dir(result_dir):
                    test_dir = find_default_child_dir(train_dir, test_name)
            if not is_usable_task_eval_dir(test_dir):
                raise FileNotFoundError(
                    f"Test directory not found for eval_mode={eval_mode}: {train_dir / test_name}"
                )

            metrics_path = test_dir / "eval_test_metrics.json"
            preds_path = test_dir / "eval_test_predictions.json"
            if not metrics_path.is_file():
                raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
            if not preds_path.is_file():
                raise FileNotFoundError(f"Prediction file not found: {preds_path}")

            srcc_matrix[t, k] = read_metric(metrics_path, "spearman")
            plcc_matrix[t, k] = read_metric(metrics_path, "pearson")
            predictions[(train_name, test_name)] = read_prediction_vector(preds_path)

    for t in range(1, size):
        for k in range(t):
            current_preds = predictions[(train_sequence[t], train_sequence[k])]
            initial_preds = predictions[(train_sequence[k], train_sequence[k])]
            stability_matrix[t, k] = safe_spearman(current_preds, initial_preds)

    return srcc_matrix, plcc_matrix, stability_matrix


def collect_joint_data(result_dir: Path, task_order: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    joint_dir = result_dir / "joint"
    if not joint_dir.is_dir():
        raise FileNotFoundError(f"Joint directory not found: {joint_dir}")

    task_labels: List[str] = []
    srcc_values: List[float] = []
    plcc_values: List[float] = []
    for task_name in task_order:
        test_dir = find_child_dir(joint_dir, task_name, "shared_only")
        if test_dir is None:
            continue
        metrics_path = test_dir / "eval_test_metrics.json"
        if not metrics_path.is_file():
            continue
        task_labels.append(task_name)
        srcc_values.append(read_metric(metrics_path, "spearman"))
        plcc_values.append(read_metric(metrics_path, "pearson"))

    if not task_labels:
        raise FileNotFoundError(f"No joint-learning evaluation outputs found under: {joint_dir}")

    return (
        np.array([srcc_values], dtype=np.float64),
        np.array([plcc_values], dtype=np.float64),
        task_labels,
    )


def collect_final_eval_scores(
    result_dir: Path,
    final_train_name: str,
    eval_datasets: Sequence[str],
    metric_key: str,
    eval_mode: str = DEFAULT_EVAL_MODE,
) -> Dict[str, float]:
    train_dir = result_dir / final_train_name
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    scores: Dict[str, float] = {}
    for test_name in eval_datasets:
        test_dir = find_child_dir(train_dir, test_name, eval_mode)
        metrics_path = test_dir / "eval_test_metrics.json" if test_dir is not None else None
        if (
            (test_dir is None or metrics_path is None or not metrics_path.is_file())
            and normalize_eval_mode(eval_mode) == default_eval_mode_for_result_dir(result_dir)
        ):
            test_dir = find_default_child_dir(train_dir, test_name)
        if test_dir is None:
            continue
        metrics_path = test_dir / "eval_test_metrics.json"
        if not metrics_path.is_file():
            continue
        scores[test_name] = read_metric(metrics_path, metric_key)
    return scores


def complete_mean(scores: Dict[str, float], expected_labels: Sequence[str]) -> Optional[float]:
    expected = list(expected_labels)
    if not expected:
        return None
    if any(label not in scores for label in expected):
        return None
    return float(np.mean([scores[label] for label in expected]))


def compute_method_metrics(result_dir: Path, task_order: Sequence[str], eval_mode: str = DEFAULT_EVAL_MODE) -> dict:
    train_sequence = discover_train_sequence(result_dir, task_order)
    if not train_sequence:
        raise FileNotFoundError(f"No recognized train directories found under: {result_dir}")

    if is_joint_experiment(train_sequence):
        srcc_matrix, plcc_matrix, task_labels = collect_joint_data(result_dir, task_order)
        final_srcc_scores = collect_final_eval_scores(
            result_dir=result_dir,
            final_train_name="joint",
            eval_datasets=DEFAULT_TEST_DATASETS,
            metric_key="spearman",
            eval_mode="shared_only",
        )
        final_plcc_scores = collect_final_eval_scores(
            result_dir=result_dir,
            final_train_name="joint",
            eval_datasets=DEFAULT_TEST_DATASETS,
            metric_key="pearson",
            eval_mode="shared_only",
        )
        internal_srcc_scores = {
            dataset: final_srcc_scores[dataset] for dataset in task_order if dataset in final_srcc_scores
        }
        external_srcc_scores = {
            dataset: score for dataset, score in final_srcc_scores.items() if dataset not in set(task_order)
        }
        internal_plcc_scores = {
            dataset: final_plcc_scores[dataset] for dataset in task_order if dataset in final_plcc_scores
        }
        external_plcc_scores = {
            dataset: score for dataset, score in final_plcc_scores.items() if dataset not in set(task_order)
        }
        external_labels = [dataset for dataset in DEFAULT_TEST_DATASETS if dataset not in set(task_order)]
        return {
            "step_labels": ["joint"],
            "task_labels": task_labels,
            "srcc_matrix": srcc_matrix,
            "plcc_matrix": plcc_matrix,
            "stability_matrix": None,
            "m_srcc": complete_mean(internal_srcc_scores, task_order),
            "m_srcc_external": complete_mean(external_srcc_scores, external_labels),
            "m_plcc": complete_mean(internal_plcc_scores, task_order),
            "m_plcc_external": complete_mean(external_plcc_scores, external_labels),
            "external_task_labels": list(external_srcc_scores.keys()),
            "external_srcc_scores": external_srcc_scores,
            "external_plcc_scores": external_plcc_scores,
            "m_pi": None,
            "m_si": None,
            "m_psi": None,
            "pi_t": None,
            "si_t": None,
            "avg_srcc_t": None,
        }

    srcc_matrix, plcc_matrix, stability_matrix = collect_task_data(
        result_dir, train_sequence, eval_mode=eval_mode
    )
    final_srcc_scores = collect_final_eval_scores(
        result_dir=result_dir,
        final_train_name=train_sequence[-1],
        eval_datasets=DEFAULT_TEST_DATASETS,
        metric_key="spearman",
        eval_mode=eval_mode,
    )
    final_plcc_scores = collect_final_eval_scores(
        result_dir=result_dir,
        final_train_name=train_sequence[-1],
        eval_datasets=DEFAULT_TEST_DATASETS,
        metric_key="pearson",
        eval_mode=eval_mode,
    )
    internal_srcc_scores = {
        dataset: final_srcc_scores[dataset] for dataset in train_sequence if dataset in final_srcc_scores
    }
    external_srcc_scores = {
        dataset: score for dataset, score in final_srcc_scores.items() if dataset not in set(train_sequence)
    }
    internal_plcc_scores = {
        dataset: final_plcc_scores[dataset] for dataset in train_sequence if dataset in final_plcc_scores
    }
    external_plcc_scores = {
        dataset: score for dataset, score in final_plcc_scores.items() if dataset not in set(train_sequence)
    }
    external_labels = [dataset for dataset in DEFAULT_TEST_DATASETS if dataset not in set(train_sequence)]

    m_si, si_t, _, _ = unified_metric(stability_matrix, mode=0)
    m_pi, pi_t, _, avg_srcc_t = unified_metric(srcc_matrix, mode=1)
    m_srcc = complete_mean(internal_srcc_scores, train_sequence)
    m_plcc = complete_mean(internal_plcc_scores, train_sequence)
    m_psi = (m_si + m_pi) / 2.0

    return {
        "step_labels": list(train_sequence),
        "task_labels": list(train_sequence),
        "srcc_matrix": srcc_matrix,
        "plcc_matrix": plcc_matrix,
        "stability_matrix": stability_matrix,
        "m_srcc": m_srcc,
        "m_srcc_external": complete_mean(external_srcc_scores, external_labels),
        "m_plcc": m_plcc,
        "m_plcc_external": complete_mean(external_plcc_scores, external_labels),
        "external_task_labels": list(external_srcc_scores.keys()),
        "external_srcc_scores": external_srcc_scores,
        "external_plcc_scores": external_plcc_scores,
        "m_pi": m_pi,
        "m_si": m_si,
        "m_psi": m_psi,
        "pi_t": pi_t,
        "si_t": si_t,
        "avg_srcc_t": avg_srcc_t,
    }


def format_float(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def build_matrix_table(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    triangular: bool = False,
) -> str:
    header = ["step\\task", *col_labels]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row_idx, row_name in enumerate(row_labels):
        row = [row_name]
        for col_idx in range(len(col_labels)):
            if triangular and col_idx > row_idx:
                row.append("-")
            else:
                row.append(format_float(float(matrix[row_idx, col_idx])))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_markdown_report(
    method_name: str,
    step_labels: Sequence[str],
    task_labels: Sequence[str],
    srcc_matrix: np.ndarray,
    plcc_matrix: np.ndarray,
    stability_matrix: Optional[np.ndarray],
    m_srcc: Optional[float],
    m_srcc_external: Optional[float],
    m_plcc: Optional[float],
    m_plcc_external: Optional[float],
    m_pi: Optional[float],
    m_si: Optional[float],
    m_psi: Optional[float],
    pi_t: Optional[Sequence[float]],
    si_t: Optional[Sequence[float]],
    avg_srcc_t: Optional[Sequence[float]],
    external_task_labels: Optional[Sequence[str]] = None,
    external_srcc_scores: Optional[Dict[str, float]] = None,
    external_plcc_scores: Optional[Dict[str, float]] = None,
    section_level: int = 1,
) -> str:
    heading = "#" * max(1, section_level)
    subheading = "#" * max(1, section_level + 1)
    title = "Continual Learning Metrics" if section_level == 1 else method_name
    lines = [
        f"{heading} {title}",
        "",
        f"- Method: `{method_name}`",
        f"- Train steps: `{', '.join(step_labels)}`",
        f"- Evaluated tasks: `{', '.join(task_labels)}`",
        f"- mSRCC: `{format_float(m_srcc)}`",
        f"- external mSRCC: `{format_float(m_srcc_external)}`",
        f"- mPLCC: `{format_float(m_plcc)}`",
        f"- external mPLCC: `{format_float(m_plcc_external)}`",
        f"- mPI: `{format_float(m_pi)}`",
        f"- mSI: `{format_float(m_si)}`",
        f"- mPSI: `{format_float(m_psi)}`",
        "",
    ]

    if pi_t is not None and si_t is not None and avg_srcc_t is not None:
        lines.extend(
            [
                f"{subheading} Per-step Values",
                "",
                "| step | task | PI_t | SI_t | avg_SRCC_t | PSI_t |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for idx, task in enumerate(step_labels, start=1):
            psi_t = (pi_t[idx - 1] + si_t[idx - 1]) / 2.0
            lines.append(
                f"| {idx} | {task} | {format_float(pi_t[idx - 1])} | {format_float(si_t[idx - 1])} | "
                f"{format_float(avg_srcc_t[idx - 1])} | {format_float(psi_t)} |"
            )

    if (
        external_task_labels is not None
        and external_srcc_scores is not None
        and external_plcc_scores is not None
    ):
        lines.extend(
            [
                f"{subheading} External Correlations",
                "",
                "Final-step SRCC and PLCC on held-out datasets that are not part of the continual training stream.",
                "",
                f"- External datasets: `{', '.join(external_task_labels) if external_task_labels else 'None'}`",
            ]
        )
        if external_task_labels:
            lines.extend(
                [
                    "",
                    "| dataset | final-step SRCC | final-step PLCC |",
                    "| --- | --- | --- |",
                ]
            )
            for dataset in external_task_labels:
                lines.append(
                    f"| {dataset} | {format_float(external_srcc_scores[dataset])} | "
                    f"{format_float(external_plcc_scores[dataset])} |"
                )
        lines.append("")

    lines.extend(
        [
            f"{subheading} SRCC Matrix",
            "",
            "Rows are training steps. Columns are evaluated tasks. Values are MOS-vs-prediction SRCC.",
            "",
            build_matrix_table(srcc_matrix, step_labels, task_labels, triangular=srcc_matrix.shape[0] == srcc_matrix.shape[1]),
            "",
        ]
    )
    if stability_matrix is not None:
        lines.extend(
            [
                f"{subheading} Stability Matrix",
                "",
                "Rows are training steps. Columns are old tasks. Values are prediction-vs-prediction SRCC "
                "between the current model and the original model for that task.",
                "",
                build_matrix_table(
                    stability_matrix,
                    step_labels,
                    task_labels,
                    triangular=stability_matrix.shape[0] == stability_matrix.shape[1],
                ),
                "",
            ]
        )
    lines.extend(
        [
            f"{subheading} PLCC Matrix",
            "",
            "Rows are training steps. Columns are evaluated tasks. Values are MOS-vs-prediction PLCC.",
            "",
            build_matrix_table(
                plcc_matrix,
                step_labels,
                task_labels,
                triangular=plcc_matrix.shape[0] == plcc_matrix.shape[1],
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_comparison_report(
    method_names: Sequence[str],
    results: Sequence[dict],
) -> str:
    lines = [
        "# Continual Learning Metrics Comparison",
        "",
        "## Summary",
        "",
        "| method | mSRCC | external mSRCC | mPLCC | external mPLCC | mPI | mSI | mPSI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for method_name, result in zip(method_names, results):
        lines.append(
            f"| {method_name} | {format_float(result['m_srcc'])} | {format_float(result['m_srcc_external'])} | "
            f"{format_float(result['m_plcc'])} | {format_float(result['m_plcc_external'])} | "
            f"{format_float(result['m_pi'])} | {format_float(result['m_si'])} | {format_float(result['m_psi'])} |"
        )

    lines.extend(["", "## Details", ""])

    for method_name, result in zip(method_names, results):
        lines.append(
            build_markdown_report(
                method_name=method_name,
                step_labels=result["step_labels"],
                task_labels=result["task_labels"],
                srcc_matrix=result["srcc_matrix"],
                plcc_matrix=result["plcc_matrix"],
                stability_matrix=result["stability_matrix"],
                m_srcc=result["m_srcc"],
                m_srcc_external=result["m_srcc_external"],
                m_plcc=result["m_plcc"],
                m_plcc_external=result["m_plcc_external"],
                m_pi=result["m_pi"],
                m_si=result["m_si"],
                m_psi=result["m_psi"],
                pi_t=result["pi_t"],
                si_t=result["si_t"],
                avg_srcc_t=result["avg_srcc_t"],
                external_task_labels=result["external_task_labels"],
                external_srcc_scores=result["external_srcc_scores"],
                external_plcc_scores=result["external_plcc_scores"],
                section_level=3,
            )
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute mSRCC, external mSRCC, mPLCC, external mPLCC, mPI, mSI, and mPSI from one or more result/<train>/<test>/ evaluation trees."
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=DEFAULT_RESULT_ROOT,
        help="Result root containing experiment directories (for example: result/).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help=(
            "Optional experiment names under --result-root. "
            "When omitted, all experiment sub-directories are scanned automatically."
        ),
    )
    parser.add_argument(
        "--eval-modes",
        nargs="+",
        default=None,
        help=(
            "Optional eval modes to compute "
            "(for example: shared_only kg oracle). "
            "When omitted, modes are auto-discovered per experiment."
        ),
    )
    parser.add_argument(
        "--order-name",
        choices=sorted(ORDER_PRESETS),
        default=None,
        help=(
            "Optional continual-learning task-order preset. "
            "When omitted, the script auto-detects order1-order6 from the experiment name and falls back to order1."
        ),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional explicit continual-learning task order. Overrides --order-name and auto-detection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "cl_metrics_compare.md",
        help="Output markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_root = args.result_root
    if not result_root.is_dir():
        raise SystemExit(f"Result directory not found: {result_root}")

    results = []
    method_names = []

    if args.experiments:
        exp_dirs = []
        for exp_name in args.experiments:
            exp_dir = result_root / exp_name
            if not exp_dir.is_dir():
                raise SystemExit(f"Experiment directory not found: {exp_dir}")
            exp_dirs.append(exp_dir)
    else:
        exp_dirs = discover_experiments(result_root)

    if not exp_dirs:
        raise SystemExit(f"No experiment directories found under: {result_root}")

    requested_eval_modes: Optional[Set[str]] = None
    if args.eval_modes:
        requested_eval_modes = {
            normalize_eval_mode(str(mode).strip()) for mode in args.eval_modes if str(mode).strip()
        }
        if not requested_eval_modes:
            raise SystemExit("--eval-modes is provided but empty after normalization.")

    skipped: List[str] = []
    for exp_dir in exp_dirs:
        try:
            task_order = resolve_task_order(exp_dir.name, cli_tasks=args.tasks, cli_order_name=args.order_name)
        except Exception as exc:
            skipped.append(f"{exp_dir.name}: {exc}")
            continue

        discovered_modes = discover_eval_modes(exp_dir, task_order)
        modes = discovered_modes
        if requested_eval_modes is not None:
            modes = [mode for mode in discovered_modes if mode in requested_eval_modes]

        if not modes:
            skipped.append(f"{exp_dir.name}: no matching eval mode")
            continue

        for eval_mode in modes:
            method_name = build_display_method_name(exp_dir.name, eval_mode, discovered_modes)
            try:
                results.append(compute_method_metrics(exp_dir, task_order, eval_mode=eval_mode))
                method_names.append(method_name)
            except Exception as exc:
                skipped.append(f"{method_name}: {exc}")

    if not results:
        raise SystemExit("No valid experiment/eval_mode combination can be computed.")

    report = build_comparison_report(
        method_names=method_names,
        results=results,
    )

    if skipped:
        skipped_lines = ["", "## Skipped", ""]
        for item in skipped:
            skipped_lines.append(f"- {item}")
        report = report.rstrip() + "\n" + "\n".join(skipped_lines) + "\n"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Saved markdown report to: {args.output}")
    print(report)


if __name__ == "__main__":
    main()
