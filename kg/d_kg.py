from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

if __package__:
    from .kg import (
        DEFAULT_QWEN3_VL_4B,
        REFERENCE_DATASETS,
        SEED,
        TEST_DATASETS,
        fit_kmeans,
        image_path_from_row,
        label_from_row,
        load_image,
        load_json_rows,
        min_distances_to_references,
        parse_csv_list,
        project_root,
        set_seed,
        softmin_weights,
    )
else:
    from kg import (
        DEFAULT_QWEN3_VL_4B,
        REFERENCE_DATASETS,
        SEED,
        TEST_DATASETS,
        fit_kmeans,
        image_path_from_row,
        label_from_row,
        load_image,
        load_json_rows,
        min_distances_to_references,
        parse_csv_list,
        project_root,
        set_seed,
        softmin_weights,
    )


FEATURE_SOURCE = "qwen3vl_4b_no_lora_description_mean_pool"


def split_json_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    configured = getattr(args, f"{split}_json", None)
    if configured:
        return Path(str(configured)).expanduser()
    return Path(args.data_root).expanduser() / dataset_name / f"{split}.json"


def description_json_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    configured = getattr(args, f"{split}_description_json", None)
    if configured:
        return Path(str(configured)).expanduser()
    return Path(args.data_root).expanduser() / dataset_name / f"{split}_description.json"


def cache_root(args: argparse.Namespace) -> Path:
    return Path(args.output_dir).expanduser() / "qwen3vl_4b_description_mean_pool"


def feature_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    return cache_root(args) / "features" / dataset_name / f"{split}.npy"


def cluster_path(args: argparse.Namespace, dataset_name: str) -> Path:
    return cache_root(args) / "clusters" / dataset_name / "centroids.pt"


def kg_output_path(args: argparse.Namespace, dataset_name: str) -> Path:
    filename = str(args.kg_filename)
    if args.write_to_data_dir:
        return Path(args.data_root).expanduser() / dataset_name / filename
    if args.kg_output_root:
        return Path(args.kg_output_root).expanduser() / dataset_name / filename
    return cache_root(args) / "kg_probs" / dataset_name / filename


def load_descriptions(path: Path, expected_len: int) -> List[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing description JSON: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list JSON for descriptions: {path}")
    if len(payload) != expected_len:
        raise ValueError(
            f"Description length mismatch for {path}: descriptions={len(payload)}, samples={expected_len}"
        )

    descriptions: List[str] = []
    for index, item in enumerate(payload):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("description", "")).strip()
        else:
            text = str(item).strip()
        if not text:
            raise ValueError(f"Empty description at index {index} in {path}")
        descriptions.append(text)
    return descriptions


class Qwen3VL4BDescriptionMeanPoolEncoder:
    def __init__(
        self,
        model_name_or_path: str,
        *,
        max_pixels: Optional[int] = None,
        eval_device: str = "cuda",
    ):
        from src.backbones import make_backbone
        from src.collator import make_collator
        from src.config import RIQAConfig
        from src.utils import filter_model_inputs, move_batch_to_device, resolve_runtime_device

        self.model_name_or_path = str(model_name_or_path)
        self.feature_dim: Optional[int] = None
        self._filter_model_inputs = filter_model_inputs
        self._move_batch_to_device = move_batch_to_device

        cfg = RIQAConfig(
            model_name_or_path=self.model_name_or_path,
            cl_method="cs_lora",
            eval_device=str(eval_device),
            use_lora=True,
            max_pixels=max_pixels,
        )
        self.cfg = cfg
        self.backbone, processor = make_backbone(cfg)
        if hasattr(self.backbone, "set_route_no_lora"):
            self.backbone.set_route_no_lora()
        self.device = resolve_runtime_device(cfg)
        self.backbone.to(self.device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.collator = make_collator(cfg, processor)

    def _messages_from_description(self, description: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": description},
                ],
            }
        ]

    def _row_to_sample(
        self,
        row: Dict[str, Any],
        image: Image.Image,
        description: str,
        sample_index: int,
    ) -> Dict[str, Any]:
        return {
            "image": image,
            "messages": self._messages_from_description(description),
            "target_val": label_from_row(row),
            "gt_score": label_from_row(row),
            "task_idx": int(row.get("task_idx", 0)),
            "source_idx": int(row.get("source_idx", 0)),
            "sample_index": int(row.get("sample_index", sample_index)),
        }

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        features = features.detach().float()
        if features.dim() == 1:
            features = features.unsqueeze(0)
        self.feature_dim = int(features.shape[-1])
        return F.normalize(features, p=2, dim=-1).cpu()

    @torch.no_grad()
    def encode_rows(
        self,
        rows: List[Dict[str, Any]],
        images: List[Image.Image],
        descriptions: List[str],
        offset: int = 0,
    ) -> torch.Tensor:
        if not rows:
            dim = 0 if self.feature_dim is None else int(self.feature_dim)
            return torch.empty(0, dim, dtype=torch.float32)
        if len(rows) != len(images) or len(rows) != len(descriptions):
            raise ValueError("Rows, images, and descriptions must have the same length.")

        samples = [
            self._row_to_sample(
                row=row,
                image=image,
                description=description,
                sample_index=offset + index,
            )
            for index, (row, image, description) in enumerate(zip(rows, images, descriptions))
        ]
        batch = self.collator(samples)
        batch = self._move_batch_to_device(batch, self.device)
        model_inputs = self._filter_model_inputs(batch)
        attention_mask = model_inputs["attention_mask"]
        if hasattr(self.backbone, "set_route_no_lora"):
            self.backbone.set_route_no_lora()

        outputs = self.backbone(**model_inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-1]
        token_mask = attention_mask.to(hidden_states.device).unsqueeze(-1).to(hidden_states.dtype)
        features = (hidden_states * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1.0)

        if int(features.shape[0]) != len(rows):
            raise RuntimeError(
                f"Mean-pool feature batch mismatch: features={int(features.shape[0])}, rows={len(rows)}"
            )
        return self._normalize_features(features)


def iter_description_batches(
    rows: List[Dict[str, Any]],
    descriptions: List[str],
    batch_size: int,
) -> Iterable[tuple[int, List[Dict[str, Any]], List[str]]]:
    for start in range(0, len(rows), batch_size):
        end = start + batch_size
        yield start, rows[start:end], descriptions[start:end]


def load_or_extract_features(
    args: argparse.Namespace,
    encoder: Qwen3VL4BDescriptionMeanPoolEncoder,
    dataset_name: str,
    split: str,
) -> np.ndarray:
    path = feature_path(args, dataset_name, split)
    if args.reuse_features and path.is_file():
        features = np.load(path).astype("float32")
        encoder.feature_dim = int(features.shape[-1])
        return features

    json_path = split_json_path(args, dataset_name, split)
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing {split} JSON for {dataset_name}: {json_path}")
    rows = load_json_rows(json_path)
    descriptions = load_descriptions(description_json_path(args, dataset_name, split), len(rows))

    features: Optional[np.ndarray] = None
    total = (len(rows) + args.batch_size - 1) // args.batch_size
    for offset, batch_rows, batch_descriptions in tqdm(
        iter_description_batches(rows, descriptions, args.batch_size),
        total=total,
        desc=f"embed-desc {dataset_name}/{split}",
    ):
        images = [load_image(image_path_from_row(row), args.max_pixels) for row in batch_rows]
        batch_features = (
            encoder.encode_rows(batch_rows, images, batch_descriptions, offset=offset)
            .numpy()
            .astype("float32")
        )
        if features is None:
            dim = int(batch_features.shape[-1])
            features = np.zeros((len(rows), dim), dtype="float32")
            encoder.feature_dim = dim
        if int(batch_features.shape[-1]) != int(features.shape[-1]):
            raise RuntimeError(
                f"Inconsistent feature dimensions for {dataset_name}/{split}: "
                f"expected {int(features.shape[-1])}, got {int(batch_features.shape[-1])}"
            )
        features[offset : offset + len(batch_rows)] = batch_features

    if features is None:
        dim = int(encoder.feature_dim or 0)
        features = np.zeros((0, dim), dtype="float32")

    if args.save_features:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, features)
    return features


def fit_dataset(
    args: argparse.Namespace,
    encoder: Qwen3VL4BDescriptionMeanPoolEncoder,
    dataset_name: str,
) -> None:
    path = cluster_path(args, dataset_name)
    if path.is_file() and not args.force_fit:
        print(f"[fit] {dataset_name}: clusters exist, skipped")
        return

    features = load_or_extract_features(args, encoder, dataset_name, "train")
    n_clusters = min(int(args.num_cluster), int(features.shape[0]))
    if n_clusters <= 0:
        raise ValueError(f"No train features available for {dataset_name}.")
    centers = fit_kmeans(features, args, n_clusters=n_clusters)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(centers), path)
    print(f"[fit] {dataset_name}: wrote {path}")


def load_centroids(args: argparse.Namespace, reference_datasets: List[str]) -> Dict[str, np.ndarray]:
    centroids: Dict[str, np.ndarray] = {}
    for dataset_name in reference_datasets:
        path = cluster_path(args, dataset_name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing cluster file for {dataset_name}: {path}")
        try:
            tensor = torch.load(path, weights_only=False, map_location="cpu")
        except TypeError:
            tensor = torch.load(path, map_location="cpu")
        centroids[dataset_name] = tensor.detach().cpu().numpy().astype("float32")
    return centroids


def infer_dataset(
    args: argparse.Namespace,
    encoder: Qwen3VL4BDescriptionMeanPoolEncoder,
    dataset_name: str,
    reference_datasets: List[str],
) -> None:
    json_path = split_json_path(args, dataset_name, "test")
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing test JSON for {dataset_name}: {json_path}")

    rows = load_json_rows(json_path)
    features = load_or_extract_features(args, encoder, dataset_name, "test")
    centroids = load_centroids(args, reference_datasets)

    records = []
    for index, (row, feature) in enumerate(tqdm(list(zip(rows, features)), desc=f"infer {dataset_name}")):
        distances = min_distances_to_references(feature, centroids, reference_datasets)
        weights = softmin_weights(distances, args.softmin_scale)
        selected_index = int(np.argmax(weights))
        records.append(
            {
                "index": int(index),
                "target": label_from_row(row),
                "image_path": image_path_from_row(row),
                "reference_datasets": reference_datasets,
                "kg_weights": [float(value) for value in weights.tolist()],
                "kg_selected_index": selected_index,
                "kg_selected_dataset": reference_datasets[selected_index],
                "distances": [float(value) for value in distances],
            }
        )

    output_path = kg_output_path(args, dataset_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)

    meta_path = output_path.with_name(f"{output_path.stem}.meta.json")
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": dataset_name,
                "num_samples": len(records),
                "reference_datasets": reference_datasets,
                "task_order": reference_datasets,
                "embedding_model": str(args.model_name_or_path),
                "num_cluster": int(args.num_cluster),
                "softmin_scale": float(args.softmin_scale),
                "source": FEATURE_SOURCE,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[infer] {dataset_name}: wrote {output_path}")


def write_run_meta(args: argparse.Namespace, reference_datasets: List[str], test_datasets: List[str]) -> None:
    root = cache_root(args)
    root.mkdir(parents=True, exist_ok=True)
    payload = vars(args).copy()
    payload["reference_datasets"] = reference_datasets
    payload["test_datasets"] = test_datasets
    with (root / "run_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


def make_encoder(args: argparse.Namespace) -> Qwen3VL4BDescriptionMeanPoolEncoder:
    return Qwen3VL4BDescriptionMeanPoolEncoder(
        model_name_or_path=args.model_name_or_path,
        max_pixels=args.max_pixels,
        eval_device=args.eval_device,
    )


def parse_args() -> argparse.Namespace:
    default_root = project_root()
    parser = argparse.ArgumentParser(description="Description-based mean-pooling KMeans KG fitting and inference.")
    parser.add_argument("--mode", choices=["fit", "infer", "all"], default="all")
    parser.add_argument("--data_root", type=str, default=str(default_root / "data"))
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_root / "kg_outputs" / "kg_description_outputs"),
    )
    parser.add_argument("--kg_output_root", type=str, default=str(default_root / "data"))
    parser.add_argument("--kg_filename", type=str, default="d_kg_probs.json")
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_QWEN3_VL_4B)
    parser.add_argument("--eval_device", type=str, default="cuda")
    parser.add_argument("--reference_datasets", type=str, default=",".join(REFERENCE_DATASETS))
    parser.add_argument("--test_datasets", type=str, default=",".join(TEST_DATASETS))
    parser.add_argument("--train_json", type=str, default=None, help="Optional single-dataset train JSON override.")
    parser.add_argument("--test_json", type=str, default=None, help="Optional single-dataset test JSON override.")
    parser.add_argument(
        "--train_description_json",
        type=str,
        default=None,
        help="Optional single-dataset train_description JSON override.",
    )
    parser.add_argument(
        "--test_description_json",
        type=str,
        default=None,
        help="Optional single-dataset test_description JSON override.",
    )
    parser.add_argument("--max_pixels", type=int, default=262144)
    parser.add_argument("--num_cluster", type=int, default=8)
    parser.add_argument("--kmeans_n_init", type=int, default=5)
    parser.add_argument("--kmeans_max_iter", type=int, default=1000)
    parser.add_argument("--kmeans_verbose", type=int, default=0)
    parser.add_argument("--kmeans_random_state", type=int, default=SEED)
    parser.add_argument("--softmin_scale", type=float, default=128.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--allow_tf32", action="store_true", default=True)
    parser.add_argument("--no_allow_tf32", action="store_false", dest="allow_tf32")
    parser.add_argument("--save_features", action="store_true", default=True)
    parser.add_argument("--no_save_features", action="store_false", dest="save_features")
    parser.add_argument("--reuse_features", action="store_true", default=True)
    parser.add_argument("--no_reuse_features", action="store_false", dest="reuse_features")
    parser.add_argument("--force_fit", action="store_true")
    parser.add_argument("--write_to_data_dir", action="store_true", default=False)
    parser.add_argument("--no_write_to_data_dir", action="store_false", dest="write_to_data_dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)

    reference_datasets = parse_csv_list(args.reference_datasets)
    test_datasets = parse_csv_list(args.test_datasets)
    if not reference_datasets:
        raise ValueError("--reference_datasets must not be empty.")
    if not test_datasets:
        raise ValueError("--test_datasets must not be empty.")
    single_dataset_override = any(
        [
            args.train_json,
            args.test_json,
            args.train_description_json,
            args.test_description_json,
        ]
    )
    if single_dataset_override and (len(reference_datasets) != 1 or len(test_datasets) != 1):
        raise ValueError(
            "--train_json/--test_json/description overrides are intended for one reference and one test dataset."
        )

    encoder = make_encoder(args)
    if args.mode in {"fit", "all"}:
        for dataset_name in reference_datasets:
            fit_dataset(args, encoder, dataset_name)

    if args.mode in {"infer", "all"}:
        for dataset_name in test_datasets:
            infer_dataset(args, encoder, dataset_name, reference_datasets)
    write_run_meta(args, reference_datasets, test_datasets)


if __name__ == "__main__":
    main()
