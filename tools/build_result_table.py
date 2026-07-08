#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


TRAIN_ORDER = ["koniq", "kadid", "pipal", "agiqa", "joint"]
ORDER_PRESETS = {
    "order1": ["koniq", "kadid", "pipal", "agiqa"],
    "order2": ["koniq", "pipal", "kadid", "agiqa"],
    "order3": ["kadid", "koniq", "pipal", "agiqa"],
    "order4": ["kadid", "pipal", "agiqa", "koniq"],
    "order5": ["agiqa", "pipal", "kadid", "koniq"],
    "order6": ["pipal", "agiqa", "koniq", "kadid"],
}
TEST_DATASETS = ["koniq", "kadid", "pipal", "agiqa", "livew", "spaq", "aigiqa20k", "tid2013", "bid", "csiq"]
# Display name -> folder name candidates under result/<train>/
TEST_DIR_CANDIDATES = {
    "koniq": ["koniq"],
    "kadid": ["kadid"],
    "pipal": ["pipal"],
    "agiqa": ["agiqa"],
    "livew": ["livew", "clive"],
    "spaq": ["spaq"],
    "aigiqa20k": ["aigiqa20k"],
    "tid2013": ["tid2013"],
    "bid": ["bid"],
    "csiq": ["csiq"],
}
VARIANT_SUFFIXES = {
    "kg": ["__kg", "_kg"],
    "i_kg": ["__i_kg", "_i_kg"],
    "d_kg": ["__d_kg", "_d_kg"],
    "scnn_kg": ["__scnn_kg", "_scnn_kg"],
    "qwen_eb_kg": ["__qwen_eb_kg", "_qwen_eb_kg"],
    "average": ["__average", "_average"],
    "sum": ["__sum", "_sum"],
    # Keep both double and single underscore for compatibility across runs.
    "oracle": ["__oracle", "_oracle"],
    "shared_only": ["__shared_only", "_shared_only"],
    "top1": ["__top1", "_top1"],
    "softmax": ["__softmax", "_softmax"],
    "score_softmax": ["__score_softmax", "_score_softmax"],
    "i_score_softmax": ["__i_score_softmax", "_i_score_softmax"],
    "d_score_softmax": ["__d_score_softmax", "_d_score_softmax"],
    "momentum_softmax": ["__momentum_softmax", "_momentum_softmax"],
}
KG_EVAL_VARIANTS = ["kg", "i_kg", "d_kg", "scnn_kg", "qwen_eb_kg"]
IMAGE_EMBEDDING_KG_EVAL_VARIANTS = ["scnn_kg", "qwen_eb_kg"]
EXPLICIT_VARIANT_SUFFIXES = {
    variant: [suffix for suffix in suffixes if suffix]
    for variant, suffixes in VARIANT_SUFFIXES.items()
}
EXPLICIT_VARIANT_SUFFIX_MATCHES = sorted(
    (
        (suffix, variant)
        for variant, suffixes in EXPLICIT_VARIANT_SUFFIXES.items()
        for suffix in suffixes
    ),
    key=lambda item: len(item[0]),
    reverse=True,
)


GATE_EVAL_SOURCE_ALIASES = {
    "qwenembedding": "qwen3_vl_embedding_2b",
    "sharedonly": "shared_only",
    "nolora": "no_lora",
    "scnn": "scnn",
}


def find_metrics_file(test_dir: Path) -> Optional[Path]:
    preferred = ["eval_test_metrics.json", "metrics.json"]
    for name in preferred:
        p = test_dir / name
        if p.is_file():
            return p

    candidates = sorted(test_dir.glob("*metrics*.json"))
    return candidates[0] if candidates else None


def read_scores(metrics_path: Path) -> Optional[Tuple[float, float]]:
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    pearson = data.get("pearson")
    spearman = data.get("spearman")
    if not isinstance(pearson, (int, float)) or not isinstance(spearman, (int, float)):
        return None
    return float(pearson), float(spearman)


def has_metrics(test_dir: Path) -> bool:
    return find_metrics_file(test_dir) is not None


def format_cell(score: Optional[Tuple[float, float]]) -> str:
    if score is None:
        return "-"
    plcc, srcc = score
    return f"{plcc:.3f}/{srcc:.3f}"


def test_dir_candidates_for_variant(test_name: str, variant: str) -> List[str]:
    base_candidates = TEST_DIR_CANDIDATES.get(test_name, [test_name])
    suffixes = VARIANT_SUFFIXES.get(variant)
    if suffixes is None:
        raise ValueError(f"unsupported table variant: {variant}")

    candidates: List[str] = []
    for base in base_candidates:
        for suffix in suffixes:
            candidates.append(f"{base}{suffix}")
    return candidates


def is_first_train_stage(train_name: str, train_names: Sequence[str]) -> bool:
    return bool(train_names) and train_name == train_names[0]


def should_fallback_to_default_eval_dir(result_dir: Path, train_name: str, train_names: Sequence[str], variant: str) -> bool:
    if table_variants_for_result_dir(result_dir) is None:
        return variant == "shared_only"
    default_variant = default_eval_variant_for_result_dir(result_dir)
    if variant == default_variant:
        return True
    return is_first_train_stage(train_name, train_names)


def should_fallback_for_test_name(variant: str, train_name: str, test_name: str) -> bool:
    del variant, train_name, test_name
    return True


def should_collect_oracle_test_name(train_name: str, test_name: str, train_names: Sequence[str]) -> bool:
    if train_name not in train_names or test_name not in train_names:
        return is_first_train_stage(train_name, train_names)
    if is_first_train_stage(train_name, train_names):
        return True
    return train_names.index(test_name) <= train_names.index(train_name)


def should_collect_test_name(variant: str, train_name: str, test_name: str) -> bool:
    del variant, train_name, test_name
    return True


def should_use_oracle_fallback(result_dir: Path, train_name: str, train_names: Sequence[str], variant: str) -> bool:
    if not is_first_train_stage(train_name, train_names):
        return False
    if variant in {
        "kg",
        "i_kg",
        "d_kg",
        "top1",
        "softmax",
        "score_softmax",
        "i_score_softmax",
        "d_score_softmax",
        "momentum_softmax",
    }:
        return True
    return False


def should_use_average_fallback(train_name: str, train_names: Sequence[str], variant: str) -> bool:
    if not is_first_train_stage(train_name, train_names):
        return False
    return variant in {
        *KG_EVAL_VARIANTS,
        "score_softmax",
        "i_score_softmax",
        "d_score_softmax",
    }


def resolve_train_order(result_dir: Path, existing_train_names: Sequence[str]) -> List[str]:
    parts = {part for part in result_dir.name.strip().lower().split("_") if part}
    matched_order_names = [order_name for order_name in ORDER_PRESETS if order_name in parts]

    if len(matched_order_names) > 1:
        raise ValueError(f"conflicting order tokens in result dir name: {result_dir.name}")

    base_order = ORDER_PRESETS[matched_order_names[0]] if matched_order_names else TRAIN_ORDER
    train_names = [name for name in base_order if name in existing_train_names]
    train_names.extend(sorted(name for name in existing_train_names if name not in train_names))
    return train_names


def collect_matrix(result_dir: Path, variant: str) -> Tuple[List[str], List[str], Dict[str, Dict[str, Optional[Tuple[float, float]]]]]:
    existing_train_names = {d.name for d in result_dir.iterdir() if d.is_dir()}
    train_names = resolve_train_order(result_dir, existing_train_names)

    matrix: Dict[str, Dict[str, Optional[Tuple[float, float]]]] = {}

    for train_name in train_names:
        train_dir = result_dir / train_name
        matrix[train_name] = {}

        for test_name in TEST_DATASETS:
            if variant == "oracle":
                should_collect = should_collect_oracle_test_name(train_name, test_name, train_names)
            else:
                should_collect = should_collect_test_name(variant, train_name, test_name)
            if not should_collect:
                matrix[train_name][test_name] = None
                continue

            test_dir: Optional[Path] = None
            if should_use_average_fallback(train_name, train_names, variant):
                for candidate in test_dir_candidates_for_variant(test_name, "average"):
                    p = train_dir / candidate
                    if p.is_dir() and has_metrics(p):
                        test_dir = p
                        break
            if test_dir is None:
                for candidate in test_dir_candidates_for_variant(test_name, variant):
                    p = train_dir / candidate
                    if p.is_dir() and has_metrics(p):
                        test_dir = p
                        break

            if (
                test_dir is None
                and should_fallback_to_default_eval_dir(result_dir, train_name, train_names, variant)
                and should_fallback_for_test_name(variant, train_name, test_name)
            ):
                if should_use_oracle_fallback(result_dir, train_name, train_names, variant):
                    if test_dir is None:
                        for candidate in test_dir_candidates_for_variant(test_name, "oracle"):
                            p = train_dir / candidate
                            if p.is_dir() and has_metrics(p):
                                test_dir = p
                                break
                if test_dir is not None:
                    matrix[train_name][test_name] = read_scores(find_metrics_file(test_dir)) if find_metrics_file(test_dir) else None
                    continue
                for base in TEST_DIR_CANDIDATES.get(test_name, [test_name]):
                    p = train_dir / base
                    if p.is_dir() and has_metrics(p):
                        test_dir = p
                        break

            if test_dir is None:
                matrix[train_name][test_name] = None
                continue

            metrics_file = find_metrics_file(test_dir)
            matrix[train_name][test_name] = read_scores(metrics_file) if metrics_file else None

    test_names = TEST_DATASETS[:]
    return train_names, test_names, matrix


def has_any_score(matrix: Dict[str, Dict[str, Optional[Tuple[float, float]]]]) -> bool:
    return any(score is not None for row in matrix.values() for score in row.values())


def has_complete_oracle_matrix(
    train_names: Sequence[str],
    matrix: Dict[str, Dict[str, Optional[Tuple[float, float]]]],
) -> bool:
    if not train_names:
        return False
    for train_idx, train_name in enumerate(train_names):
        for test_name in train_names[: train_idx + 1]:
            if matrix.get(train_name, {}).get(test_name) is None:
                return False
    return True


def build_markdown_table(train_names: List[str], test_names: List[str], matrix: Dict[str, Dict[str, Optional[Tuple[float, float]]]]) -> str:
    header = ["train\\test", *test_names]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]

    for train in train_names:
        row = [train]
        for test in test_names:
            row.append(format_cell(matrix.get(train, {}).get(test)))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def is_default_eval_dir_name(dir_name: str) -> bool:
    return any(dir_name == candidate for candidates in TEST_DIR_CANDIDATES.values() for candidate in candidates)


def detect_explicit_variant_from_dir_name(dir_name: str) -> Optional[str]:
    for suffix, variant in EXPLICIT_VARIANT_SUFFIX_MATCHES:
        if dir_name.endswith(suffix):
            return variant
    return None


def scan_result_dir_variants(result_dir: Path, *, include_first_stage: bool = True) -> Tuple[set[str], bool]:
    explicit_variants: set[str] = set()
    has_default_eval_dir = False
    existing_train_names = {d.name for d in result_dir.iterdir() if d.is_dir()}
    train_names = resolve_train_order(result_dir, existing_train_names)
    first_train_name = train_names[0] if train_names else None

    for train_dir in result_dir.iterdir():
        if not train_dir.is_dir():
            continue
        if not include_first_stage and train_dir.name == first_train_name:
            continue
        for child in train_dir.iterdir():
            if not child.is_dir():
                continue
            variant = detect_explicit_variant_from_dir_name(child.name)
            if variant is not None:
                explicit_variants.add(variant)
            elif is_default_eval_dir_name(child.name):
                has_default_eval_dir = True

    return explicit_variants, has_default_eval_dir


def is_default_softmax_only_result_dir(result_dir: Path) -> bool:
    explicit_variants, has_default_eval_dir = scan_result_dir_variants(result_dir)
    return has_default_eval_dir and not explicit_variants


def _has_order_token(value: str | Path | None) -> bool:
    if value is None:
        return False
    parts = [part for part in str(value).strip().lower().split("_") if part]
    return any(part.startswith("order") and part[5:].isdigit() for part in parts)


def _split_order_suffix(experiment: str) -> tuple[str, str | None]:
    normalized = str(experiment).strip().lower()
    parts = [part for part in normalized.split("_") if part]
    matched_order_tokens = [part for part in parts if part in ORDER_PRESETS]
    if not matched_order_tokens:
        return normalized, None
    if len(set(matched_order_tokens)) > 1:
        raise ValueError(f"conflicting order tokens in {experiment}: {matched_order_tokens}")
    order_name = matched_order_tokens[0]
    filtered_parts = [part for part in parts if part != order_name]
    if not filtered_parts:
        raise ValueError(f"invalid experiment name `{experiment}`")
    return "_".join(filtered_parts), order_name


def _split_gate_eval_source_suffix(experiment: str) -> tuple[str, str]:
    normalized = str(experiment).strip().lower()
    for source_name in sorted(GATE_EVAL_SOURCE_ALIASES, key=len, reverse=True):
        suffix = f"_{source_name}"
        if normalized.endswith(suffix):
            base_experiment = normalized[: -len(suffix)]
            if not base_experiment:
                raise ValueError(f"invalid experiment name `{experiment}`")
            return base_experiment, GATE_EVAL_SOURCE_ALIASES[source_name]
    return normalized, "no_lora"


def should_include_kg_in_gated_eval_bundle(method: str, gate_eval_source: str, *, ordered_experiment: bool = False) -> bool:
    if ordered_experiment:
        return False
    normalized_method = str(method).strip().lower()
    normalized_source = str(gate_eval_source).strip().lower()
    if normalized_method == "cs_lora" and normalized_source in {"scnn", "qwen3_vl_embedding_2b"}:
        return False
    return True


def kg_eval_variants_for_gated_bundle(method: str, gate_eval_source: str, *, ordered_experiment: bool = False) -> List[str]:
    if ordered_experiment:
        return []
    if should_include_kg_in_gated_eval_bundle(method, gate_eval_source):
        return KG_EVAL_VARIANTS
    return IMAGE_EMBEDDING_KG_EVAL_VARIANTS


def default_eval_variant_for_result_dir(result_dir: Path) -> str:
    detected_variant = detect_default_eval_variant_from_metrics(result_dir)
    if detected_variant is not None:
        return detected_variant
    experiment = result_dir.name
    experiment_without_order, _ = _split_order_suffix(experiment)
    base_experiment, gate_eval_source = _split_gate_eval_source_suffix(experiment_without_order)
    if (base_experiment == "cs_lora" or base_experiment.startswith("cs_lora_")) and gate_eval_source in {
        "scnn",
        "qwen3_vl_embedding_2b",
    }:
        return "softmax"
    return "shared_only"


def detect_default_eval_variant_from_metrics(result_dir: Path) -> Optional[str]:
    supported_variants = set(VARIANT_SUFFIXES)
    for train_dir in sorted((path for path in result_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
        for child in sorted((path for path in train_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
            if not is_default_eval_dir_name(child.name):
                continue
            metrics_file = find_metrics_file(child)
            if metrics_file is None:
                continue
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            route = str(data.get("eval_route", "")).strip().lower()
            if route in supported_variants:
                return route
    return None


def expected_eval_variants_for_result_dir(result_dir: Path) -> Optional[List[str]]:
    experiment = result_dir.name
    experiment_without_order, order_name = _split_order_suffix(experiment)
    base_experiment, gate_eval_source = _split_gate_eval_source_suffix(experiment_without_order)
    ordered_experiment = order_name is not None or _has_order_token(experiment)

    if base_experiment == "cs_lora" or base_experiment.startswith("cs_lora_"):
        variants = ["shared_only"]
        default_variant = default_eval_variant_for_result_dir(result_dir)
        if default_variant not in variants:
            variants.append(default_variant)
        variants.extend(["average", "sum"])
        variants.extend(kg_eval_variants_for_gated_bundle("cs_lora", gate_eval_source, ordered_experiment=ordered_experiment))
        variants.extend(["top1", "softmax", "score_softmax", "i_score_softmax", "d_score_softmax", "momentum_softmax"])
        if default_variant != "softmax":
            variants.append("oracle")
        return list(dict.fromkeys(variants))

    if base_experiment == "cl_singlemr_kg":
        return [*KG_EVAL_VARIANTS, "average", "sum"]

    if base_experiment in {"cl_singlemr_lwf_kg", "cl_mutimr_kg"}:
        return KG_EVAL_VARIANTS

    return None


def table_variants_for_result_dir(result_dir: Path) -> Optional[List[str]]:
    try:
        variants = expected_eval_variants_for_result_dir(result_dir)
    except ValueError:
        return None

    if variants is None:
        return None

    existing_train_names = {d.name for d in result_dir.iterdir() if d.is_dir()}
    train_names = resolve_train_order(result_dir, existing_train_names)
    multi_stage = len(train_names) > 1
    explicit_variants, has_default_eval_dir = scan_result_dir_variants(
        result_dir,
        include_first_stage=not multi_stage,
    )
    default_variant = default_eval_variant_for_result_dir(result_dir)
    present_variants: List[str] = []
    if has_default_eval_dir and default_variant in variants:
        present_variants.append(default_variant)
    present_variants.extend(
        variant for variant in variants if variant in explicit_variants and variant not in present_variants
    )
    present_variants.extend(
        variant for variant in sorted(explicit_variants) if variant not in present_variants
    )
    if present_variants:
        return present_variants
    return list(variants)


def build_multi_variant_tables(result_dir: Path, variants: Sequence[str]) -> str:
    sections: List[str] = []
    for variant in variants:
        train_names, test_names, matrix = collect_matrix(result_dir, variant)
        if not has_any_score(matrix):
            continue
        title = f"## {variant}"
        sections.append(f"{title}\n\n{build_markdown_table(train_names, test_names, matrix)}")
    return "\n".join(sections)


def build_single_variant_table(result_dir: Path) -> str:
    train_names, test_names, matrix = collect_matrix(result_dir, "shared_only")
    return build_markdown_table(train_names, test_names, matrix)


def flatten_paths(path_groups: Optional[Sequence[Sequence[Path]]]) -> List[Path]:
    if not path_groups:
        return []
    return [path for group in path_groups for path in group]


def default_output_path_for(result_dir: Path) -> Path:
    base_name = result_dir.name or "result"
    return Path(__file__).resolve().parent / f"{base_name}_table.md"


def resolve_output_paths(result_dirs: List[Path], outputs: List[Path]) -> List[Path]:
    if not outputs:
        return [default_output_path_for(result_dir) for result_dir in result_dirs]

    if len(result_dirs) == 1 and len(outputs) == 1:
        return outputs

    if len(outputs) == len(result_dirs):
        return outputs

    if len(outputs) == 1:
        output_root = outputs[0]
        if output_root.suffix:
            raise SystemExit(
                "When passing multiple --result-dir values, --output must be either a directory "
                "or the same number of paths as --result-dir."
            )
        return [output_root / f"{result_dir.name}_table.md" for result_dir in result_dirs]

    raise SystemExit("The number of --output paths must be 1 or match the number of --result-dir paths.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate result/<train>/<test>/*metrics*.json into PLCC/SRCC tables "
            "for continual-learning result directories."
        )
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        nargs="+",
        action="append",
        help="One or more result directories. Repeat the flag or pass multiple paths.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        nargs="+",
        action="append",
        help="Output markdown path(s). For multiple result dirs, provide one output dir or matching output files.",
    )
    args = parser.parse_args()

    result_dirs = flatten_paths(args.result_dir) or [Path(__file__).resolve().parent / "result"]
    output_paths = resolve_output_paths(result_dirs, flatten_paths(args.output))

    for result_dir, output_path in zip(result_dirs, output_paths):
        if not result_dir.is_dir():
            raise SystemExit(f"result dir not found: {result_dir}")

        multi_table_variants = table_variants_for_result_dir(result_dir)
        if multi_table_variants is not None:
            table_md = build_multi_variant_tables(result_dir, multi_table_variants)
        else:
            table_md = build_single_variant_table(result_dir)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table_md, encoding="utf-8")
        print(f"[{result_dir}] -> {output_path}")
        print(table_md)


if __name__ == "__main__":
    main()
