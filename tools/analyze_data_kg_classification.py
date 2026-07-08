#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional


DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUTPUT_DIR = Path("analyze_data")
DEFAULT_OUTPUT = Path("data_kg_classification.md")
DEFAULT_D_KG_OUTPUT = Path("data_d_kg_classification.md")
DEFAULT_I_KG_OUTPUT = Path("data_i_kg_classification.md")
DEFAULT_SCNN_KG_OUTPUT = Path("data_scnn_kg_classification.md")
DEFAULT_QWEN_EB_KG_OUTPUT = Path("data_qwen_eb_kg_classification.md")
DEFAULT_CLASS_NAMES = ["koniq", "kadid", "pipal", "agiqa"]
DATASET_ORDER = ["koniq", "kadid", "pipal", "agiqa", "aigiqa20k", "livew", "spaq", "tid2013", "bid", "csiq"]
WEIGHT_FIELDS = ("kg_weights", "weights", "probs", "probabilities", "task_probs", "route_weights")
SELECTED_INDEX_FIELDS = ("kg_selected_index", "selected_index", "task_idx", "route_index")
KG_FILENAMES = {
    "kg": "kg_probs.json",
    "d_kg": "d_kg_probs.json",
    "i_kg": "i_kg_probs.json",
    "scnn_kg": "scnn_kg_probs.json",
    "qwen_eb_kg": "qwen_eb_kg_probs.json",
}
MODE_CHOICES = ("auto", *KG_FILENAMES)
DEFAULT_OUTPUTS = {
    "kg": DEFAULT_OUTPUT,
    "d_kg": DEFAULT_D_KG_OUTPUT,
    "i_kg": DEFAULT_I_KG_OUTPUT,
    "scnn_kg": DEFAULT_SCNN_KG_OUTPUT,
    "qwen_eb_kg": DEFAULT_QWEN_EB_KG_OUTPUT,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze per-dataset KG probability JSON files and print KG classification tables."
    )
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default="auto",
        help=(
            "JSON mode to analyze: kg reads kg_probs.json; d_kg reads d_kg_probs.json; "
            "i_kg reads i_kg_probs.json; scnn_kg reads scnn_kg_probs.json; "
            "qwen_eb_kg reads qwen_eb_kg_probs.json; auto analyzes every available mode. Default: auto"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Root that contains per-dataset KG JSON files. Default: {DEFAULT_DATA_ROOT}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for auto-mode markdown outputs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Markdown output path for a single explicit --mode. In auto mode, use --output-dir. "
            "Each mode uses a data_<mode>_classification.md filename by default."
        ),
    )
    parser.add_argument(
        "--class-names",
        nargs="+",
        default=DEFAULT_CLASS_NAMES,
        help="Fallback class names whose order matches the KG probability vector.",
    )
    parser.add_argument(
        "--no-print",
        action="store_true",
        help="Write markdown only; do not print the table to stdout.",
    )
    return parser.parse_args()


def pick_weight_field(record: Dict, class_names: List[str]) -> str:
    for field in WEIGHT_FIELDS:
        value = record.get(field)
        if isinstance(value, list) and len(value) == len(class_names):
            return field
    raise ValueError(f"Cannot find a matching KG weight field in record keys: {sorted(record.keys())}")


def pick_selected_index_field(record: Dict) -> Optional[str]:
    for field in SELECTED_INDEX_FIELDS:
        value = record.get(field)
        if isinstance(value, int):
            return field
    return None


def find_kg_json_files(data_root: Path, kg_filename: str, *, required: bool = True) -> List[Path]:
    files = sorted(data_root.glob(f"*/{kg_filename}"))
    if not files:
        if not required:
            return []
        raise FileNotFoundError(f"No {kg_filename} files found under {data_root}.")

    order = {name: idx for idx, name in enumerate(DATASET_ORDER)}
    return sorted(files, key=lambda p: (order.get(p.parent.name, len(order)), p.parent.name))


def resolve_modes_and_files(data_root: Path, requested_mode: str) -> List[tuple[str, str, List[Path]]]:
    if requested_mode != "auto":
        kg_filename = KG_FILENAMES[requested_mode]
        return [(requested_mode, kg_filename, find_kg_json_files(data_root, kg_filename))]

    resolved = []
    for mode in KG_FILENAMES:
        kg_filename = KG_FILENAMES[mode]
        files = find_kg_json_files(data_root, kg_filename, required=False)
        if files:
            resolved.append((mode, kg_filename, files))

    if not resolved:
        expected = ", ".join(KG_FILENAMES.values())
        raise FileNotFoundError(f"No KG JSON files ({expected}) found under {data_root}.")
    return resolved


def resolve_output_path(args: argparse.Namespace, mode: str, multiple_modes: bool) -> Path:
    if args.output is not None:
        if multiple_modes:
            raise ValueError("--output can only be used with an explicit single --mode. Use --output-dir for auto mode.")
        return args.output
    return args.output_dir / DEFAULT_OUTPUTS[mode]


def load_meta(meta_file: Path) -> Dict[str, object]:
    if not meta_file.is_file():
        return {}
    payload = json.loads(meta_file.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def resolve_class_names(meta: Dict[str, object], fallback_class_names: List[str]) -> List[str]:
    for key in ("task_order", "reference_datasets", "class_names"):
        names = meta.get(key)
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return [str(name) for name in fallback_class_names]


def load_kg_summary(kg_json_file: Path, class_names: List[str]) -> Dict[str, object]:
    records = json.loads(kg_json_file.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"KG JSON file is empty or malformed: {kg_json_file}")

    weight_field = pick_weight_field(records[0], class_names)
    selected_index_field = pick_selected_index_field(records[0])
    weights: List[List[float]] = []
    argmax_counts = [0] * len(class_names)

    for record in records:
        values = record.get(weight_field)
        if not isinstance(values, list) or len(values) != len(class_names):
            raise ValueError(f"Invalid KG weight vector in {kg_json_file}")

        vector = [float(v) for v in values]
        weights.append(vector)

        selected_index = record.get(selected_index_field) if selected_index_field else None
        if not isinstance(selected_index, int) or not 0 <= selected_index < len(class_names):
            selected_index = max(range(len(vector)), key=vector.__getitem__)
        argmax_counts[selected_index] += 1

    avg_probs = [mean(col) for col in zip(*weights)]
    total = len(weights)
    argmax_ratios = [count / total for count in argmax_counts]
    dominant_index = max(range(len(avg_probs)), key=avg_probs.__getitem__)

    return {
        "weight_field": weight_field,
        "selected_index_field": selected_index_field or "argmax(weight_field)",
        "num_samples": total,
        "avg_probs": avg_probs,
        "argmax_ratios": argmax_ratios,
        "dominant_class": class_names[dominant_index],
        "class_names": class_names,
    }


def build_markdown(data_root: Path, mode: str, kg_filename: str, summaries: Dict[str, Dict[str, object]]) -> str:
    first_summary = next(iter(summaries.values()))
    class_names = first_summary["class_names"]
    class_header = " | ".join(class_names)
    class_sep = " | ".join(["---:"] * len(class_names))
    weight_field = first_summary["weight_field"]
    selected_index_field = first_summary["selected_index_field"]
    mode_label = mode.upper()

    lines = [
        f"# {data_root.name} {mode_label} classification statistics",
        "",
        f"- data root: `{data_root}`",
        f"- json filename: `{kg_filename}`",
        f"- weight field: `{weight_field}`",
        f"- selected index field: `{selected_index_field}`",
        f"- classes: `{', '.join(class_names)}`",
        "",
        "## Average probability by dataset",
        "",
        "| dataset | samples | " + class_header + " | dominant |",
        "| --- | ---: | " + class_sep + " | --- |",
    ]

    for dataset, summary in summaries.items():
        avg_probs = " | ".join(f"{value:.4f}" for value in summary["avg_probs"])
        lines.append(f"| {dataset} | {summary['num_samples']} | {avg_probs} | {summary['dominant_class']} |")

    lines.extend(
        [
            "",
            "## Argmax distribution by dataset",
            "",
            "| dataset | samples | " + class_header + " |",
            "| --- | ---: | " + class_sep + " |",
        ]
    )

    for dataset, summary in summaries.items():
        argmax_probs = " | ".join(f"{value:.4f}" for value in summary["argmax_ratios"])
        lines.append(f"| {dataset} | {summary['num_samples']} | {argmax_probs} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    mode_files = resolve_modes_and_files(args.data_root, args.mode)
    multiple_modes = len(mode_files) > 1

    for mode, kg_filename, kg_json_files in mode_files:
        output = resolve_output_path(args, mode, multiple_modes)
        output.parent.mkdir(parents=True, exist_ok=True)

        summaries: Dict[str, Dict[str, object]] = {}
        for kg_json_file in kg_json_files:
            dataset = kg_json_file.parent.name
            meta = load_meta(kg_json_file.with_name(f"{kg_json_file.stem}.meta.json"))
            class_names = resolve_class_names(meta, args.class_names)
            summaries[dataset] = load_kg_summary(kg_json_file, class_names)

        markdown = build_markdown(args.data_root, mode, kg_filename, summaries)
        output.write_text(markdown, encoding="utf-8")
        if not args.no_print:
            print(markdown)
        print(f"Wrote markdown to {output}")


if __name__ == "__main__":
    main()
