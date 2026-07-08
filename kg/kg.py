from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None


REFERENCE_DATASETS = ["koniq", "kadid", "pipal", "agiqa"]
TEST_DATASETS = [
    "koniq",
    "kadid",
    "pipal",
    "agiqa",
    "aigiqa20k",
    "livew",
    "spaq",
    "tid2013",
    "bid",
    "csiq",
]
DEFAULT_QWEN3_VL_4B = ""
FEATURE_SOURCE = "qwen3vl_4b_no_lora_visual"
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def project_root() -> Path:
    return PROJECT_ROOT


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json_rows(json_path: Path) -> List[Dict[str, Any]]:
    with json_path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list JSON: {json_path}")
    return rows


def image_path_from_row(row: Dict[str, Any]) -> str:
    images = row.get("images")
    if isinstance(images, list) and images:
        return str(images[0])
    image_path = row.get("image_path")
    if image_path:
        return str(image_path)
    raise ValueError(f"Sample is missing images/image_path: {row}")


def label_from_row(row: Dict[str, Any]) -> float:
    for key in ("label", "target", "gt_score", "mos"):
        if key in row and row[key] is not None:
            return float(row[key])
    return 0.0


def resize_to_max_pixels(image: Image.Image, max_pixels: Optional[int]) -> Image.Image:
    if max_pixels is None:
        return image

    max_pixels = int(max_pixels)
    if max_pixels <= 0:
        return image

    width, height = image.size
    area = width * height
    if area <= max_pixels:
        return image

    scale = math.sqrt(max_pixels / float(area))
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


def load_image(path: str, max_pixels: Optional[int] = None) -> Image.Image:
    with Image.open(path) as image:
        return resize_to_max_pixels(image.convert("RGB"), max_pixels)


class Qwen3VL4BVisualEncoder:
    def __init__(
        self,
        model_name_or_path: str,
        instruction: str,
        *,
        max_pixels: Optional[int] = None,
        eval_device: str = "cuda",
    ):
        from src.backbones import make_backbone
        from src.collator import make_collator
        from src.config import RIQAConfig
        from src.model import RIQA
        from src.utils import filter_model_inputs, move_batch_to_device, resolve_runtime_device

        self.model_name_or_path = str(model_name_or_path)
        self.visual_dim: Optional[int] = None
        self.instruction = instruction
        self._filter_model_inputs = filter_model_inputs
        self._move_batch_to_device = move_batch_to_device

        cfg = RIQAConfig(
            model_name_or_path=self.model_name_or_path,
            cl_method="cs_lora",
            eval_device=str(eval_device),
            use_lora=True,
            max_pixels=max_pixels,
        )
        backbone, processor = make_backbone(cfg)
        self.model = RIQA(cfg, backbone)
        self.model.backbone.set_route_no_lora()
        self.device = resolve_runtime_device(cfg)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.collator = make_collator(cfg, processor)

    def _normalize_messages(self, messages: Any) -> List[Dict[str, Any]]:
        if not isinstance(messages, list):
            messages = []

        normalized: List[Dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue

            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if isinstance(content, list):
                multimodal_content: List[Dict[str, Any]] = []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    item_type = str(item.get("type", "")).lower()
                    if item_type == "image":
                        multimodal_content.append({"type": "image"})
                    elif item_type == "text":
                        multimodal_content.append({"type": "text", "text": str(item.get("text", ""))})
                if not any(item.get("type") == "image" for item in multimodal_content):
                    multimodal_content.insert(0, {"type": "image"})
                normalized.append({"role": role, "content": multimodal_content})
                continue

            text_content = str(content).replace("<image>", "").strip()
            if not text_content:
                text_content = self.instruction
            normalized.append(
                {
                    "role": role,
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": text_content},
                    ],
                }
            )

        if not normalized:
            normalized = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": self.instruction},
                    ],
                }
            ]
        return normalized

    def _row_to_sample(self, row: Dict[str, Any], image: Image.Image, sample_index: int) -> Dict[str, Any]:
        messages = self._normalize_messages(row.get("messages"))
        return {
            "image": image,
            "messages": messages,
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
        self.visual_dim = int(features.shape[-1])
        return F.normalize(features, p=2, dim=-1).cpu()

    @torch.no_grad()
    def encode_rows(self, rows: List[Dict[str, Any]], images: List[Image.Image], offset: int = 0) -> torch.Tensor:
        if not rows:
            dim = 0 if self.visual_dim is None else int(self.visual_dim)
            return torch.empty(0, dim, dtype=torch.float32)
        samples = [
            self._row_to_sample(row=row, image=image, sample_index=offset + index)
            for index, (row, image) in enumerate(zip(rows, images))
        ]
        batch = self.collator(samples)
        batch = self._move_batch_to_device(batch, self.device)
        model_inputs = self._filter_model_inputs(batch)
        self.model.backbone.set_route_no_lora()
        _ = self.model(**model_inputs)
        features = self.model.backbone.get_last_visual_feature()
        if features is None:
            raise RuntimeError("Failed to collect Qwen3-VL-4B visual features from the default visual forward pass.")
        if int(features.shape[0]) != len(rows):
            raise RuntimeError(
                f"Visual feature batch mismatch: features={int(features.shape[0])}, rows={len(rows)}"
            )
        return self._normalize_features(features)


def iter_batches(rows: List[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def split_json_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    configured = getattr(args, f"{split}_json", None)
    if configured:
        return Path(str(configured)).expanduser()
    return Path(args.data_root).expanduser() / dataset_name / f"{split}.json"


def cache_root(args: argparse.Namespace) -> Path:
    return Path(args.output_dir).expanduser() / "qwen3vl_4b_visual"


def feature_path(args: argparse.Namespace, dataset_name: str, split: str) -> Path:
    return cache_root(args) / "features" / dataset_name / f"{split}.npy"


def cluster_path(args: argparse.Namespace, dataset_name: str) -> Path:
    return cache_root(args) / "clusters" / dataset_name / "centroids.pt"


def kg_output_path(args: argparse.Namespace, dataset_name: str) -> Path:
    if args.write_to_data_dir:
        return Path(args.data_root).expanduser() / dataset_name / "kg_probs.json"
    if args.kg_output_root:
        return Path(args.kg_output_root).expanduser() / dataset_name / "kg_probs.json"
    return cache_root(args) / "kg_probs" / dataset_name / "kg_probs.json"


def load_or_extract_features(
    args: argparse.Namespace,
    encoder,
    dataset_name: str,
    split: str,
) -> np.ndarray:
    path = feature_path(args, dataset_name, split)
    if args.reuse_features and path.is_file():
        features = np.load(path).astype("float32")
        encoder.visual_dim = int(features.shape[-1])
        return features

    json_path = split_json_path(args, dataset_name, split)
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing {split} JSON for {dataset_name}: {json_path}")
    rows = load_json_rows(json_path)

    features: Optional[np.ndarray] = None
    offset = 0
    for batch_rows in tqdm(iter_batches(rows, args.batch_size), total=(len(rows) + args.batch_size - 1) // args.batch_size, desc=f"embed {dataset_name}/{split}"):
        images = [load_image(image_path_from_row(row), args.max_pixels) for row in batch_rows]
        batch_features = encoder.encode_rows(batch_rows, images, offset=offset).numpy().astype("float32")
        if features is None:
            dim = int(batch_features.shape[-1])
            features = np.zeros((len(rows), dim), dtype="float32")
            encoder.visual_dim = dim
        if int(batch_features.shape[-1]) != int(features.shape[-1]):
            raise RuntimeError(
                f"Inconsistent feature dimensions for {dataset_name}/{split}: "
                f"expected {int(features.shape[-1])}, got {int(batch_features.shape[-1])}"
            )
        features[offset : offset + len(batch_rows)] = batch_features
        offset += len(batch_rows)

    if features is None:
        dim = int(encoder.visual_dim or 0)
        features = np.zeros((0, dim), dtype="float32")

    if args.save_features:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, features)
    return features


def squared_euclidean_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    y = np.asarray(y, dtype="float32")
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T
    distances = x_norm + y_norm - 2.0 * np.matmul(x, y.T)
    return np.maximum(distances, 0.0)


def fit_kmeans_numpy(
    features: np.ndarray,
    n_clusters: int,
    n_init: int,
    max_iter: int,
    random_state: int,
    verbose: int,
) -> np.ndarray:
    features = np.asarray(features, dtype="float32")
    rng = np.random.default_rng(random_state)
    best_centers = None
    best_inertia = None
    n_samples = int(features.shape[0])

    for init_idx in range(n_init):
        centers = features[rng.choice(n_samples, size=n_clusters, replace=False)].copy()
        labels = None
        for _ in range(max_iter):
            distances = squared_euclidean_distances(features, centers)
            new_labels = np.argmin(distances, axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for cluster_idx in range(n_clusters):
                mask = labels == cluster_idx
                centers[cluster_idx] = features[mask].mean(axis=0) if np.any(mask) else features[rng.integers(0, n_samples)]

        distances = squared_euclidean_distances(features, centers)
        inertia = float(np.sum(np.min(distances, axis=1)))
        if verbose:
            print(f"[kmeans numpy] init {init_idx + 1}/{n_init}, inertia={inertia:.4f}")
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()

    assert best_centers is not None
    return best_centers.astype("float32")


def fit_kmeans(features: np.ndarray, args: argparse.Namespace, n_clusters: int) -> np.ndarray:
    if KMeans is not None:
        estimator = KMeans(
            n_clusters=n_clusters,
            n_init=args.kmeans_n_init,
            max_iter=args.kmeans_max_iter,
            verbose=args.kmeans_verbose,
            random_state=args.kmeans_random_state,
        )
        estimator.fit(features)
        return estimator.cluster_centers_.astype("float32")

    return fit_kmeans_numpy(
        features,
        n_clusters=n_clusters,
        n_init=args.kmeans_n_init,
        max_iter=args.kmeans_max_iter,
        random_state=args.kmeans_random_state,
        verbose=args.kmeans_verbose,
    )


def fit_dataset(args: argparse.Namespace, encoder, dataset_name: str) -> None:
    path = cluster_path(args, dataset_name)
    if path.is_file() and not args.force_fit:
        print(f"[fit] {dataset_name}: clusters exist, skipped")
        return

    features = load_or_extract_features(args, encoder, dataset_name, "train")
    n_clusters = min(int(args.num_cluster), int(features.shape[0]))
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


def softmin_weights(distances: List[float], scale: float) -> np.ndarray:
    tensor = torch.tensor(distances, dtype=torch.float32)
    return F.softmin(tensor * float(scale), dim=0).cpu().numpy()


def min_distances_to_references(
    sample_feature: np.ndarray,
    centroids: Dict[str, np.ndarray],
    reference_datasets: List[str],
) -> List[float]:
    distances = []
    for dataset_name in reference_datasets:
        squared = squared_euclidean_distances(sample_feature[None, :], centroids[dataset_name])
        distances.append(float(np.sqrt(np.min(squared))))
    return distances


def infer_dataset(
    args: argparse.Namespace,
    encoder,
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

    meta_path = output_path.with_name("kg_probs.meta.json")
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


def make_encoder(args: argparse.Namespace):
    return Qwen3VL4BVisualEncoder(
        model_name_or_path=args.model_name_or_path,
        instruction=args.instruction,
        max_pixels=args.max_pixels,
    )


def parse_args() -> argparse.Namespace:
    default_root = project_root()
    parser = argparse.ArgumentParser(description="Qwen3-VL-Embedding KMeans KG fitting and inference.")
    parser.add_argument("--mode", choices=["fit", "infer", "all"], default="all")
    parser.add_argument("--data_root", type=str, default=str(default_root / "data"))
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_root / "kg_outputs" / "kg_qwen3_outputs"),
    )
    parser.add_argument("--kg_output_root", type=str, default=str(default_root / "data"))
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_QWEN3_VL_4B)
    parser.add_argument("--eval_device", type=str, default="cuda")
    parser.add_argument("--reference_datasets", type=str, default=",".join(REFERENCE_DATASETS))
    parser.add_argument("--test_datasets", type=str, default=",".join(TEST_DATASETS))
    parser.add_argument("--train_json", type=str, default=None, help="Optional single-dataset train JSON override.")
    parser.add_argument("--test_json", type=str, default=None, help="Optional single-dataset test JSON override.")
    parser.add_argument("--instruction", type=str, default="Represent image quality, artifacts, and visual distortions for no-reference image quality assessment.")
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
    if (args.train_json or args.test_json) and (len(reference_datasets) != 1 or len(test_datasets) != 1):
        raise ValueError("--train_json/--test_json overrides are intended for one reference and one test dataset.")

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
