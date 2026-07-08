#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional


DEFAULT_RESULT_DIR = Path("result/cs_lora/agiqa")
DEFAULT_VARIANT = "softmax"
DEFAULT_CLASS_NAMES = ["koniq", "kadid", "pipal", "agiqa"]
DATASET_ORDER = ["koniq", "kadid", "pipal", "agiqa", "aigiqa20k", "livew", "spaq", "tid2013", "bid", "csiq"]
PROBABILITY_FIELDS = ("gate_softmax", "route_class_weights", "gate_values")


class MissingProbabilityField(ValueError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the final agiqa stage under result/cs_lora "
            "and summarize dataset-wise routing probabilities as markdown."
        )
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help=f"Final-stage directory to analyze. Default: {DEFAULT_RESULT_DIR}",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        help="Prediction variant suffix to read, for example shared_only, softmax, or momentum_softmax.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cs_lora_agiqa_probs.md"),
        help="Markdown output path.",
    )
    parser.add_argument(
        "--class-names",
        nargs="+",
        default=DEFAULT_CLASS_NAMES,
        help="Seen class names whose order matches the routing probability vector.",
    )
    return parser.parse_args()


def pick_probability_field(record: Dict, class_names: List[str]) -> str:
    for field in PROBABILITY_FIELDS:
        value = record.get(field)
        if isinstance(value, list) and len(value) == len(class_names):
            return field
    raise MissingProbabilityField(f"Cannot find a matching probability field in record keys: {sorted(record.keys())}")


def find_prediction_files(result_dir: Path, variant: str) -> List[Path]:
    files = sorted(result_dir.glob(f"*__{variant}/eval_test_predictions.json"))
    if not files:
        raise FileNotFoundError(f"No prediction files found under {result_dir} for variant {variant!r}.")

    def dataset_name(path: Path) -> str:
        return path.parent.name.rsplit("__", 1)[0]

    order = {name: idx for idx, name in enumerate(DATASET_ORDER)}
    return sorted(files, key=lambda p: (order.get(dataset_name(p), len(order)), dataset_name(p)))


def load_probabilities(prediction_file: Path, class_names: List[str]) -> Dict:
    records = json.loads(prediction_file.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Prediction file is empty or malformed: {prediction_file}")

    field = pick_probability_field(records[0], class_names)
    probs: List[List[float]] = []
    argmax_counts = [0] * len(class_names)

    for record in records:
        values = record.get(field)
        if not isinstance(values, list) or len(values) != len(class_names):
            raise ValueError(f"Invalid probability vector in {prediction_file}")
        vector = [float(v) for v in values]
        probs.append(vector)
        argmax_counts[max(range(len(vector)), key=vector.__getitem__)] += 1

    avg_probs = [mean(col) for col in zip(*probs)]
    total = len(probs)
    argmax_ratios = [count / total for count in argmax_counts]
    dominant_index = max(range(len(avg_probs)), key=avg_probs.__getitem__)

    return {
        "probability_field": field,
        "num_samples": total,
        "avg_probs": avg_probs,
        "argmax_ratios": argmax_ratios,
        "dominant_class": class_names[dominant_index],
    }


def build_markdown(
    result_dir: Path,
    variant: str,
    summaries: Dict[str, Dict],
    probability_field: str,
    class_names: List[str],
    skipped_files: Optional[List[str]] = None,
) -> str:
    class_header = " | ".join(class_names)
    class_sep = " | ".join(["---:"] * len(class_names))
    lines = [
        "# cs_lora final agiqa routing probabilities",
        "",
        f"- result dir: `{result_dir}`",
        f"- variant: `{variant}`",
        f"- probability field: `{probability_field}`",
        f"- classes: `{', '.join(class_names)}`",
        "",
    ]

    if skipped_files:
        lines.extend(
            [
                "## Skipped files",
                "",
                "These prediction files do not contain routing probability fields. This is expected for `shared_only` outputs.",
                "",
            ]
        )
        for path in skipped_files:
            lines.append(f"- `{path}`")
        lines.append("")

    if not summaries:
        lines.extend(
            [
                "No routing probability summaries were generated.",
                "",
                "Use a routed variant such as `softmax`, `momentum_softmax`, `top1`, `kg`, or `oracle`.",
                "",
            ]
        )
        return "\n".join(lines)

    lines.extend(
        [
            "## Average probability by dataset",
            "",
            "| dataset | samples | " + class_header + " | dominant |",
            "| --- | ---: | " + class_sep + " | --- |",
        ]
    )

    for dataset, summary in summaries.items():
        avg_probs = " | ".join(f"{value:.4f}" for value in summary["avg_probs"])
        lines.append(
            f"| {dataset} | {summary['num_samples']} | {avg_probs} | {summary['dominant_class']} |"
        )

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
    class_names = [str(name) for name in args.class_names]
    prediction_files = find_prediction_files(args.result_dir, args.variant)

    summaries: Dict[str, Dict] = {}
    probability_field = None
    skipped_files: List[str] = []
    for prediction_file in prediction_files:
        dataset = prediction_file.parent.name.rsplit("__", 1)[0]
        try:
            summary = load_probabilities(prediction_file, class_names)
        except MissingProbabilityField as exc:
            skipped_files.append(f"{prediction_file} ({exc})")
            continue
        summaries[dataset] = summary
        probability_field = probability_field or summary["probability_field"]

    markdown = build_markdown(
        args.result_dir,
        args.variant,
        summaries,
        probability_field or "unknown",
        class_names,
        skipped_files,
    )
    args.output.write_text(markdown, encoding="utf-8")
    print(f"Wrote markdown to {args.output}")


if __name__ == "__main__":
    main()
