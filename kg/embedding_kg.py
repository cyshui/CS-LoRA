from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

if __package__:
    from .kg import (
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
from src.gate_embedding import (
    QWEN3_VL_EMBEDDING_2B_MODEL_NAME,
    Qwen3VLEmbeddingImageEncoder,
    SCNNImageEncoder,
)


SOURCE_CONFIG = {
    "scnn": {
        "feature_source": "scnn_pretrained_image_embedding",
        "cache_name": "scnn_image_embedding",
        "kg_filename": "scnn_kg_probs.json",
    },
    "qwen_eb": {
        "feature_source": "qwen3_vl_embedding_2b_image_embedding",
        "cache_name": "qwen3_vl_embedding_2b",
        "kg_filename": "qwen_eb_kg_probs.json",
    },
}


def split_json_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    configured = getattr(args, f"{split}_json", None)
    if configured:
        return Path(str(configured)).expanduser()
    return Path(args.data_root).expanduser() / dataset_name / f"{split}.json"


def cache_root(args: argparse.Namespace) -> Path:
    return Path(args.output_dir).expanduser() / SOURCE_CONFIG[args.embedding_source]["cache_name"]


def feature_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    return cache_root(args) / "features" / dataset_name / f"{split}.npy"


def cluster_path(args: argparse.Namespace, dataset_name: str) -> Path:
    return cache_root(args) / "clusters" / dataset_name / "centroids.pt"


def kg_output_path(args: argparse.Namespace, dataset_name: str) -> Path:
    if args.write_to_data_dir:
        return Path(args.data_root).expanduser() / dataset_name / args.kg_filename
    if args.kg_output_root:
        return Path(args.kg_output_root).expanduser() / dataset_name / args.kg_filename
    return cache_root(args) / "kg_probs" / dataset_name / args.kg_filename


class ImageEmbeddingEncoder:
    def __init__(self, args: argparse.Namespace):
        self.source = str(args.embedding_source)
        self.device = torch.device(args.eval_device)
        self.feature_dim: Optional[int] = None
        if self.source == "scnn":
            self.encoder = SCNNImageEncoder(weights_path=args.scnn_weights)
        elif self.source == "qwen_eb":
            self.encoder = Qwen3VLEmbeddingImageEncoder(model_name_or_path=args.model_name_or_path)
        else:
            raise ValueError(f"Unsupported embedding source: {self.source}")
        self.feature_dim = int(self.encoder.embedding_dim)

    @torch.no_grad()
    def encode_images(self, images: List[object]) -> torch.Tensor:
        features = self.encoder.encode_images(images, device=self.device).detach().float()
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.dim() != 2:
            raise RuntimeError(f"Expected 2D image embeddings, got shape={tuple(features.shape)}")
        self.feature_dim = int(features.shape[-1])
        return F.normalize(features, p=2, dim=-1).cpu()


def iter_batches(rows: List[Dict], batch_size: int) -> Iterable[tuple[int, List[Dict]]]:
    for start in range(0, len(rows), batch_size):
        yield start, rows[start : start + batch_size]


def load_or_extract_features(
    args: argparse.Namespace,
    encoder: ImageEmbeddingEncoder,
    dataset_name: str,
    split: str,
) -> np.ndarray:
    path = feature_path(args, dataset_name, split)
    if args.reuse_features and path.is_file():
        features = np.load(path).astype("float32")
        if features.ndim != 2:
            raise ValueError(f"Cached features must be 2D: {path}, shape={features.shape}")
        encoder.feature_dim = int(features.shape[-1])
        return features

    json_path = split_json_path(args, dataset_name, split)
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing {split} JSON for {dataset_name}: {json_path}")
    rows = load_json_rows(json_path)
    features: Optional[np.ndarray] = None
    total = (len(rows) + args.batch_size - 1) // args.batch_size
    for offset, batch_rows in tqdm(
        iter_batches(rows, args.batch_size),
        total=total,
        desc=f"embed-{args.embedding_source} {dataset_name}/{split}",
    ):
        images = [load_image(image_path_from_row(row), args.max_pixels) for row in batch_rows]
        batch_features = encoder.encode_images(images).numpy().astype("float32")
        if int(batch_features.shape[0]) != len(batch_rows):
            raise RuntimeError(
                f"Embedding batch mismatch: features={batch_features.shape[0]}, rows={len(batch_rows)}"
            )
        if features is None:
            features = np.zeros((len(rows), int(batch_features.shape[-1])), dtype="float32")
        features[offset : offset + len(batch_rows)] = batch_features

    if features is None:
        features = np.zeros((0, int(encoder.feature_dim or 0)), dtype="float32")
    if args.save_features:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, features)
    return features


def fit_dataset(args: argparse.Namespace, encoder: ImageEmbeddingEncoder, dataset_name: str) -> None:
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
    centroids = {}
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
    encoder: ImageEmbeddingEncoder,
    dataset_name: str,
    reference_datasets: List[str],
) -> None:
    rows = load_json_rows(split_json_path(args, dataset_name, "test"))
    features = load_or_extract_features(args, encoder, dataset_name, "test")
    centroids = load_centroids(args, reference_datasets)
    records = []
    for index, (row, feature) in enumerate(tqdm(zip(rows, features), total=len(rows), desc=f"infer {dataset_name}")):
        distances = min_distances_to_references(feature, centroids, reference_datasets)
        weights = softmin_weights(distances, args.softmin_scale)
        selected_index = int(np.argmax(weights))
        records.append(
            {
                "index": index,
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
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    embedding_model = args.scnn_weights if args.embedding_source == "scnn" else args.model_name_or_path
    meta = {
        "dataset": dataset_name,
        "num_samples": len(records),
        "reference_datasets": reference_datasets,
        "task_order": reference_datasets,
        "embedding_model": str(embedding_model),
        "embedding_dim": int(encoder.feature_dim or 0),
        "num_cluster": int(args.num_cluster),
        "softmin_scale": float(args.softmin_scale),
        "source": SOURCE_CONFIG[args.embedding_source]["feature_source"],
    }
    meta_path = output_path.with_name(f"{Path(args.kg_filename).stem}.meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[infer] {dataset_name}: wrote {output_path}")


def parse_args(embedding_source: str) -> argparse.Namespace:
    if embedding_source not in SOURCE_CONFIG:
        raise ValueError(f"Unsupported embedding source: {embedding_source}")
    root = project_root()
    config = SOURCE_CONFIG[embedding_source]
    parser = argparse.ArgumentParser(description=f"{embedding_source} image-embedding KMeans KG fitting and inference.")
    parser.add_argument("--mode", choices=["fit", "infer", "all"], default="all")
    parser.add_argument("--data_root", default=str(root / "data"))
    parser.add_argument(
        "--output_dir",
        default=str(root / "kg_outputs" / "kg_embedding_outputs"),
    )
    parser.add_argument("--kg_output_root", default=str(root / "data"))
    parser.add_argument("--kg_filename", default=config["kg_filename"])
    parser.add_argument("--model_name_or_path", default=QWEN3_VL_EMBEDDING_2B_MODEL_NAME)
    parser.add_argument("--scnn_weights", default=str(root / "pretrained_scnn" / "scnn.pkl"))
    parser.add_argument("--eval_device", default="cuda")
    parser.add_argument("--reference_datasets", default=",".join(REFERENCE_DATASETS))
    parser.add_argument("--test_datasets", default=",".join(TEST_DATASETS))
    parser.add_argument("--train_json", default=None)
    parser.add_argument("--test_json", default=None)
    parser.add_argument("--max_pixels", type=int, default=None)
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
    args = parser.parse_args()
    args.embedding_source = embedding_source
    return args


def main(embedding_source: str) -> None:
    args = parse_args(embedding_source)
    set_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    reference_datasets = parse_csv_list(args.reference_datasets)
    test_datasets = parse_csv_list(args.test_datasets)
    if not reference_datasets or not test_datasets:
        raise ValueError("--reference_datasets and --test_datasets must not be empty.")
    if (args.train_json or args.test_json) and (len(reference_datasets) != 1 or len(test_datasets) != 1):
        raise ValueError("--train_json/--test_json overrides require one reference and one test dataset.")
    encoder = ImageEmbeddingEncoder(args)
    if args.mode in {"fit", "all"}:
        for dataset_name in reference_datasets:
            fit_dataset(args, encoder, dataset_name)
    if args.mode in {"infer", "all"}:
        for dataset_name in test_datasets:
            infer_dataset(args, encoder, dataset_name, reference_datasets)
    root = cache_root(args)
    root.mkdir(parents=True, exist_ok=True)
    run_meta = vars(args).copy()
    run_meta.update(reference_datasets=reference_datasets, test_datasets=test_datasets)
    (root / "run_meta.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
