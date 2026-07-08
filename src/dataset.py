import json
import os
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset as TorchDataset, Sampler


@dataclass
class DatasetConfig:
    dataset_dir: str = field(default=None, metadata={"help": "Dataset directory containing train.json and test.json"})
    train_json: Optional[str] = field(default=None, metadata={"help": "Path to train JSON file in messages/images/label format"})
    test_json: Optional[str] = field(default=None, metadata={"help": "Path to test JSON file in messages/images/label format"})

    def __post_init__(self):
        if self.dataset_dir:
            if self.train_json is None:
                self.train_json = os.path.join(self.dataset_dir, "train.json")
            if self.test_json is None:
                self.test_json = os.path.join(self.dataset_dir, "test.json")

class Dataset(TorchDataset):
    def __init__(self, sample_map: Dict[str, Dict], split: str = "train", cfg: Optional[DatasetConfig] = None, en_print: bool = True):
        assert split in ("train", "test")
        self.sample_map = sample_map
        self.cfg = cfg or DatasetConfig()

        self.item_list = list(self.sample_map.keys())
        self.indices_by_source: Dict[int, List[int]] = {}
        self.source_names: Dict[int, str] = {}
        for idx, sample_id in enumerate(self.item_list):
            sample = self.sample_map[sample_id]
            source_idx = int(sample.get("source_idx", 0))
            self.indices_by_source.setdefault(source_idx, []).append(idx)
            self.source_names.setdefault(source_idx, str(sample.get("source_name", f"source_{source_idx}")))

        if en_print:
            print(f"Loaded {len(self.item_list)} valid samples for {split}")

    def __len__(self) -> int:
        return len(self.item_list)

    @staticmethod
    def _resize_to_max_pixels(image: Image.Image, max_pixels: Optional[int]) -> Image.Image:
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

    def _load_and_process_image(self, image_path: str) -> Image.Image:
        try:
            image = Image.open(image_path).convert("RGB")
            return self._resize_to_max_pixels(image, getattr(self.cfg, "max_pixels", None))
        except Exception as exc:
            raise RuntimeError(f"Error loading image {image_path}: {exc}") from exc

    def __getitem__(self, idx: int) -> Dict:
        sample_id = self.item_list[idx]
        data = self.sample_map[sample_id]
        image = self._load_and_process_image(data["image_path"])

        return {
            "sample_id": str(sample_id),
            "sample_index": int(data.get("sample_index", idx)),
            "image": image,
            "image_path": str(data["image_path"]),
            "messages": data["messages"],
            "target_val": data["target_val"],
            "gt_score": data.get("gt_score", data["target_val"]),
            "replay_score": data.get("replay_score", None),
            "sample_type": data.get("sample_type", "replay" if bool(data.get("is_replay", False)) else "current"),
            "is_replay": bool(data.get("is_replay", False)),
            "task_idx": int(data.get("task_idx", getattr(self.cfg, "cl_task_idx", 0))),
            "source_idx": int(data.get("source_idx", 0)),
            "source_name": str(data.get("source_name", "source_0")),
        }


class MixedReplayDataset(TorchDataset):

    def __init__(
        self,
        current_dataset: Dataset,
        replay_dataset: Optional[Dataset],
        replay_ratio: float,
        seed: int = 42,
        single_replay_task_per_batch: bool = False,
    ):
        self.current_dataset = current_dataset
        self.replay_dataset = replay_dataset
        self.replay_ratio = float(max(0.0, min(0.95, replay_ratio)))
        self.seed = int(seed)
        self.single_replay_task_per_batch = bool(single_replay_task_per_batch)

        self.current_len = len(self.current_dataset)
        self.replay_pool_len = 0 if self.replay_dataset is None else len(self.replay_dataset)
        self.replay_indices: List[int] = []
        self.replay_indices_by_task: Dict[int, List[int]] = {}
        self.replay_task_ids: List[int] = []
        if self.replay_dataset is not None and self.replay_pool_len > 0:
            if hasattr(self.replay_dataset, "item_list") and hasattr(self.replay_dataset, "sample_map"):
                for local_idx, sample_id in enumerate(self.replay_dataset.item_list):
                    sample = self.replay_dataset.sample_map[sample_id]
                    global_idx = self.current_len + local_idx
                    self.replay_indices.append(global_idx)
                    task_id = int(sample.get("task_idx", 0))
                    self.replay_indices_by_task.setdefault(task_id, []).append(global_idx)
            else:
                for local_idx in range(self.replay_pool_len):
                    sample = self.replay_dataset[local_idx]
                    global_idx = self.current_len + local_idx
                    self.replay_indices.append(global_idx)
                    task_id = int(sample.get("task_idx", 0))
                    self.replay_indices_by_task.setdefault(task_id, []).append(global_idx)
            self.replay_task_ids = sorted(self.replay_indices_by_task.keys())

    def __len__(self) -> int:
        return self.current_len + self.replay_pool_len

    def __getitem__(self, idx: int) -> Dict:
        if idx < self.current_len:
            return self.current_dataset[idx]
        if self.replay_dataset is None:
            raise IndexError(f"Replay dataset is empty, but got replay idx={idx}")
        replay_idx = idx - self.current_len
        return self.replay_dataset[replay_idx]


class ReplayRatioBatchSampler(Sampler[List[int]]):

    def __init__(self, dataset: MixedReplayDataset, batch_size: int, replay_ratio: float, seed: int = 42, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if dataset.current_len <= 0:
            raise ValueError("Current dataset must contain at least one sample.")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.replay_ratio = float(max(0.0, min(0.95, replay_ratio)))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        self.replay_batch_size = 0
        self.current_batch_size = self.batch_size
        self.single_replay_task_per_batch = bool(getattr(self.dataset, "single_replay_task_per_batch", False))
        if self.dataset.replay_pool_len > 0 and self.replay_ratio > 0.0:
            replay_batch_size = int(round(self.batch_size * self.replay_ratio))
            if replay_batch_size <= 0:
                replay_batch_size = 1
            if replay_batch_size >= self.batch_size:
                replay_batch_size = self.batch_size - 1
            if replay_batch_size <= 0:
                raise ValueError(
                    "Unable to allocate replay samples inside each batch. "
                    "Increase train_batch_size or lower replay_ratio."
                )
            self.replay_batch_size = replay_batch_size
            self.current_batch_size = self.batch_size - self.replay_batch_size
            if not self.dataset.replay_indices:
                raise ValueError("Replay pool is non-empty, but no replay task ids were found.")

        if self.current_batch_size <= 0:
            raise ValueError(
                "Each batch must contain at least one current-task sample. "
                "Lower replay_ratio or increase train_batch_size."
            )

        if self.drop_last:
            self.num_batches = self.dataset.current_len // self.current_batch_size
        else:
            self.num_batches = math.ceil(self.dataset.current_len / float(self.current_batch_size))
        self.num_batches = max(1, int(self.num_batches))

        self.effective_current_len = self.num_batches * self.current_batch_size
        self.effective_replay_len = self.num_batches * self.replay_batch_size
        total = self.effective_current_len + self.effective_replay_len
        self.actual_replay_ratio = (self.effective_replay_len / float(total)) if total > 0 else 0.0
        self.reuses_current = self.effective_current_len > self.dataset.current_len
        self.reuses_replay = self.replay_batch_size > 0 and self.effective_replay_len > self.dataset.replay_pool_len
        self.reuses_replay_within_task = False
        self.reuses_replay_within_batch = self.replay_batch_size > self.dataset.replay_pool_len

    def __len__(self) -> int:
        return self.num_batches

    def _draw_indices(self, pool: List[int], cursor: int, count: int, rng: random.Random):
        if count == 0:
            return [], cursor, pool
        if not pool:
            raise ValueError("Attempted to draw from an empty pool.")

        result: List[int] = []
        pool_len = len(pool)
        while len(result) < count:
            if cursor >= pool_len:
                rng.shuffle(pool)
                cursor = 0
            take = min(count - len(result), pool_len - cursor)
            result.extend(pool[cursor: cursor + take])
            cursor += take
        return result, cursor, pool

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        current_pool = list(range(self.dataset.current_len))
        rng.shuffle(current_pool)
        current_cursor = 0

        replay_pool: List[int] = []
        replay_cursor = 0
        replay_pools_by_task: Dict[int, List[int]] = {}
        replay_cursors_by_task: Dict[int, int] = {}
        replay_task_order: List[int] = []
        replay_task_cursor = 0
        if self.replay_batch_size > 0:
            if self.single_replay_task_per_batch:
                replay_pools_by_task = {
                    task_id: list(indices)
                    for task_id, indices in self.dataset.replay_indices_by_task.items()
                    if indices
                }
                if not replay_pools_by_task:
                    raise ValueError("single_replay_task_per_batch requires non-empty replay task pools.")
                for indices in replay_pools_by_task.values():
                    rng.shuffle(indices)
                replay_cursors_by_task = {task_id: 0 for task_id in replay_pools_by_task}
                replay_task_order = list(replay_pools_by_task.keys())
                rng.shuffle(replay_task_order)
            else:
                replay_pool = list(self.dataset.replay_indices)
                rng.shuffle(replay_pool)

        for _ in range(self.num_batches):
            batch, current_cursor, current_pool = self._draw_indices(
                current_pool,
                current_cursor,
                self.current_batch_size,
                rng,
            )
            if self.replay_batch_size > 0:
                if self.single_replay_task_per_batch:
                    if replay_task_cursor >= len(replay_task_order):
                        rng.shuffle(replay_task_order)
                        replay_task_cursor = 0
                    replay_task_id = replay_task_order[replay_task_cursor]
                    replay_task_cursor += 1
                    replay_batch, replay_cursors_by_task[replay_task_id], replay_pools_by_task[replay_task_id] = self._draw_indices(
                        replay_pools_by_task[replay_task_id],
                        replay_cursors_by_task[replay_task_id],
                        self.replay_batch_size,
                        rng,
                    )
                else:
                    replay_batch, replay_cursor, replay_pool = self._draw_indices(
                        replay_pool,
                        replay_cursor,
                        self.replay_batch_size,
                        rng,
                    )
                batch.extend(replay_batch)
            rng.shuffle(batch)
            yield batch


class CyclingBatchSampler(Sampler[List[int]]):

    def __init__(self, dataset: TorchDataset, batch_size: int, seed: int = 42, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        dataset_len = len(dataset)
        if dataset_len <= 0:
            raise ValueError("Dataset must contain at least one sample.")

        self.dataset = dataset
        self.dataset_len = int(dataset_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        if self.drop_last:
            self.num_batches = self.dataset_len // self.batch_size
        else:
            self.num_batches = math.ceil(self.dataset_len / float(self.batch_size))
        self.num_batches = int(self.num_batches)
        if self.num_batches <= 0:
            raise ValueError(
                "No full batches can be formed. Increase dataset size, lower batch_size, or disable drop_last."
            )

        self.effective_len = self.num_batches * self.batch_size
        self.reuses_samples = self.effective_len > self.dataset_len
        self.reuses_within_batch = self.batch_size > self.dataset_len

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        pool = list(range(self.dataset_len))
        rng.shuffle(pool)
        cursor = 0

        for _ in range(self.num_batches):
            batch: List[int] = []
            while len(batch) < self.batch_size:
                if cursor >= len(pool):
                    if self.drop_last:
                        break
                    rng.shuffle(pool)
                    cursor = 0
                take = min(self.batch_size - len(batch), len(pool) - cursor)
                batch.extend(pool[cursor: cursor + take])
                cursor += take
            if not batch:
                continue
            yield batch


class SingleSourceBatchSampler(Sampler[List[int]]):

    def __init__(self, dataset: Dataset, batch_size: int, seed: int = 42, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(dataset) <= 0:
            raise ValueError("Dataset must contain at least one sample.")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        self.indices_by_source = {
            int(source_idx): list(indices)
            for source_idx, indices in getattr(self.dataset, "indices_by_source", {}).items()
            if indices
        }
        if not self.indices_by_source:
            raise ValueError("SingleSourceBatchSampler requires per-source sample indices.")

        self.num_batches_by_source: Dict[int, int] = {}
        for source_idx, indices in self.indices_by_source.items():
            if self.drop_last:
                num_batches = len(indices) // self.batch_size
            else:
                num_batches = math.ceil(len(indices) / float(self.batch_size))
            if num_batches > 0:
                self.num_batches_by_source[source_idx] = int(num_batches)

        self.num_batches = sum(self.num_batches_by_source.values())
        if self.num_batches <= 0:
            raise ValueError(
                "No batches can be formed. Increase dataset size or disable drop_last for joint_learning."
            )

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        batch_specs: List[List[int]] = []
        for source_idx, indices in self.indices_by_source.items():
            shuffled_indices = list(indices)
            rng.shuffle(shuffled_indices)
            if self.drop_last:
                usable_len = (len(shuffled_indices) // self.batch_size) * self.batch_size
                shuffled_indices = shuffled_indices[:usable_len]
            for start in range(0, len(shuffled_indices), self.batch_size):
                batch = shuffled_indices[start:start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                if batch:
                    batch_specs.append(batch)

        rng.shuffle(batch_specs)
        yield from batch_specs

class DatasetProcessor:
    """
    sample_map:
        sample_id -> {
            'image_path': str,
            'target_val': float,
            'messages': List[Dict],
        }

    JSON format requirements:
        Required keys: images,label
        Optional keys: messages
    """

    def __init__(self, cfg: Optional[DatasetConfig] = None, en_print: bool = True):
        self.cfg = cfg or DatasetConfig()
        self.sample_map_by_split = self._load_samples(en_print=en_print)

    @staticmethod
    def _normalize_messages(messages: Any) -> List[Dict[str, Any]]:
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
                if not any(x.get("type") == "image" for x in multimodal_content):
                    multimodal_content.insert(0, {"type": "image"})
                normalized.append({"role": role, "content": multimodal_content})
                continue

            text_content = str(content).replace("<image>", "")
            normalized.append(
                {
                    "role": role,
                    "content": [
                        {"type": "text", "text": text_content},
                        {"type": "image"},
                    ],
                }
            )
        if not normalized:
            normalized = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ""}]}]
        return normalized

    @staticmethod
    def _derive_source_name(json_path: str, source_idx: int) -> str:
        parent_name = os.path.basename(os.path.dirname(json_path))
        if parent_name:
            return parent_name
        file_name = os.path.splitext(os.path.basename(json_path))[0]
        if file_name:
            return file_name
        return f"source_{int(source_idx)}"

    def _load_split_from_json(
        self,
        json_path: str,
        split: str,
        en_print: bool,
        source_idx: int = 0,
        source_name: Optional[str] = None,
    ) -> Dict[str, Dict]:
        with open(json_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

        if not isinstance(rows, list):
            raise ValueError(f"Expected a list in {json_path}, got {type(rows)}")

        sample_map: Dict[str, Dict] = {}
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue

            images = row.get("images")
            label = row.get("label")
            messages = row.get("messages", [])

            if not isinstance(images, list) or len(images) == 0:
                if en_print:
                    print(f"Warning: missing images for sample index={idx} in {json_path}, skipping.")
                continue
            if label is None:
                if en_print:
                    print(f"Warning: missing label for sample index={idx} in {json_path}, skipping.")
                continue

            image_path = str(images[0]).strip()

            if not os.path.exists(image_path):
                if en_print:
                    print(f"Warning: image file missing for sample index={idx}: {image_path}")
                continue

            try:
                target_val = float(label)
            except (TypeError, ValueError):
                if en_print:
                    print(f"Warning: invalid label for sample index={idx}: {label}, skipping.")
                continue

            normalized_messages = self._normalize_messages(messages)
            sample_id = f"{split}_{idx}"
            sample_map[sample_id] = {
                "sample_index": int(idx),
                "image_path": image_path,
                "target_val": target_val,
                "messages": normalized_messages,
                "source_idx": int(source_idx),
                "source_name": str(source_name or self._derive_source_name(json_path, source_idx)),
            }

        if en_print:
            print(f"Loaded {len(sample_map)} samples from {json_path}")
        return sample_map

    def _load_split_from_json_list(self, json_paths: str, split: str, en_print: bool) -> Dict[str, Dict]:
        paths = [x.strip() for x in str(json_paths).split(";") if x.strip()]
        if not paths:
            return {}
        if len(paths) <= 1:
            return self._load_split_from_json(
                paths[0],
                split=split,
                en_print=en_print,
                source_idx=0,
                source_name=self._derive_source_name(paths[0], 0),
            )

        merged: Dict[str, Dict] = {}
        for source_idx, json_path in enumerate(paths):
            source_name = self._derive_source_name(json_path, source_idx)
            local_map = self._load_split_from_json(
                json_path,
                split=split,
                en_print=en_print,
                source_idx=source_idx,
                source_name=source_name,
            )
            for sample_id, sample in local_map.items():
                merged[f"{split}_{source_idx}_{sample_id}"] = sample

        if en_print:
            print(f"Merged {len(paths)} {split} json files into {len(merged)} samples")
        return merged

    def _load_samples(self, en_print: bool) -> Dict[str, Dict[str, Dict]]:
        sample_map_by_split: Dict[str, Dict[str, Dict]] = {}

        if self.cfg.train_json:
            sample_map_by_split["train"] = self._load_split_from_json_list(self.cfg.train_json, split="train", en_print=en_print)

        if self.cfg.test_json:
            sample_map_by_split["test"] = self._load_split_from_json_list(self.cfg.test_json, split="test", en_print=en_print)

        if not sample_map_by_split:
            raise ValueError("Please provide at least one split json: --train_json and/or --test_json.")

        return sample_map_by_split

    @staticmethod
    def _select_evenly_spaced_by_target(candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if k <= 0 or not candidates:
            return []
        if k >= len(candidates):
            return list(candidates)

        sorted_candidates = sorted(
            candidates,
            key=lambda item: (
                float(item["gt_score"]),
                int(item["sample_idx"]),
            ),
        )
        last_idx = len(sorted_candidates) - 1
        selected_positions: List[int] = []
        for step in range(k):
            if k == 1:
                position = last_idx // 2
            else:
                position = int(round(step * last_idx / float(k - 1)))
            position = max(0, min(last_idx, position))
            while position in selected_positions and position < last_idx:
                position += 1
            while position in selected_positions and position > 0:
                position -= 1
            if position not in selected_positions:
                selected_positions.append(position)

        selected_positions = sorted(selected_positions)
        return [sorted_candidates[position] for position in selected_positions]

    @staticmethod
    def _select_random_candidates(candidates: List[Dict[str, Any]], k: int, rng: random.Random) -> List[Dict[str, Any]]:
        if k <= 0 or not candidates:
            return []
        if k >= len(candidates):
            selected = list(candidates)
            rng.shuffle(selected)
            return selected
        return rng.sample(candidates, k)

    @staticmethod
    def _load_replay_rows_from_embedded_json(
        *,
        replay_json_path: str,
        default_task_idx: int,
    ) -> List[Dict[str, Any]]:
        with open(replay_json_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError(f"Replay source must be list json: {replay_json_path}")

        grouped_rows: Dict[tuple[int, str], List[Dict[str, Any]]] = {}
        for row_idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            images = row.get("images")
            if not isinstance(images, list) or len(images) == 0:
                continue
            image_path = str(images[0]).strip()
            if not os.path.exists(image_path):
                continue
            try:
                gt_score = float(row.get("gt_score", row.get("label")))
                replay_score = float(row.get("replay_score"))
            except (TypeError, ValueError):
                continue

            task_idx = int(row.get("task_idx", default_task_idx))
            source_name = str(
                row.get("source_name", DatasetProcessor._derive_source_name(replay_json_path, task_idx))
            )
            sample_idx = int(row.get("sample_index", row_idx))
            grouped_rows.setdefault((task_idx, source_name), []).append(
                {
                    "task_idx": task_idx,
                    "pred_path": replay_json_path,
                    "source_json": replay_json_path,
                    "source_name": source_name,
                    "sample_idx": sample_idx,
                    "gt_score": gt_score,
                    "replay_score": replay_score,
                    "row": row,
                }
            )

        parsed_groups: List[Dict[str, Any]] = []
        for (task_idx, source_name), candidates in sorted(grouped_rows.items(), key=lambda item: item[0][0]):
            parsed_groups.append(
                {
                    "task_idx": task_idx,
                    "pred_path": replay_json_path,
                    "source_json": replay_json_path,
                    "source_name": source_name,
                    "candidates": candidates,
                }
            )
        return parsed_groups

    @staticmethod
    def build_replay_sample_map_from_eval(
        replay_sources: str,
        replay_total_len: int = 0,
        seed: int = 42,
        en_print: bool = True,
    ) -> Dict[str, Dict]:
        """
        Build replay samples from eval result files.
        Format: result_json|source_json;result_json|source_json;... or replay_source.json;...
        source_json must be a list with fields: images, label, optional messages.
        replay_total_len controls the total replay size and is split evenly across sources.
        """
        if replay_sources is None or str(replay_sources).strip() == "":
            return {}

        result: Dict[str, Dict] = {}
        entries = [x.strip() for x in str(replay_sources).split(";") if x.strip()]

        parsed_sources: List[Dict[str, Any]] = []
        next_task_idx = 0
        for entry in entries:
            parts = [x.strip() for x in entry.split("|")]
            if len(parts) == 1:
                source_groups = DatasetProcessor._load_replay_rows_from_embedded_json(
                    replay_json_path=parts[0],
                    default_task_idx=next_task_idx,
                )
                if not source_groups and en_print:
                    print(f"Replay source[{next_task_idx}] has no valid embedded replay rows in {parts[0]}, skipped.")
                parsed_sources.extend(source_groups)
                if source_groups:
                    next_task_idx = max(next_task_idx, max(int(group["task_idx"]) for group in source_groups) + 1)
                continue
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid replay source entry: `{entry}`. Expected `result_json|source_json` or `replay_source.json`."
                )

            pred_path, source_json = parts
            with open(pred_path, "r", encoding="utf-8") as f:
                pred_rows = json.load(f)
            with open(source_json, "r", encoding="utf-8") as f:
                source_rows = json.load(f)

            if not isinstance(pred_rows, list) or not isinstance(source_rows, list):
                raise ValueError(f"Replay source must be list json: {entry}")

            index_to_pred: Dict[int, float] = {}
            for rec in pred_rows:
                if not isinstance(rec, dict):
                    continue
                idx = rec.get("index")
                pred = rec.get("pred")
                if idx is None or pred is None or not isinstance(idx, int):
                    continue
                if idx < 0 or idx >= len(source_rows):
                    continue
                try:
                    index_to_pred[idx] = float(pred)
                except (TypeError, ValueError):
                    continue

            candidates: List[Dict[str, Any]] = []
            for sample_idx in dict.fromkeys(index_to_pred.keys()):
                row = source_rows[sample_idx]
                if not isinstance(row, dict):
                    continue
                images = row.get("images")
                if not isinstance(images, list) or len(images) == 0:
                    continue
                image_path = str(images[0]).strip()
                if not os.path.exists(image_path):
                    continue
                try:
                    gt_score = float(row.get("gt_score", row.get("label")))
                except (TypeError, ValueError):
                    continue
                candidates.append(
                    {
                        "task_idx": next_task_idx,
                        "pred_path": pred_path,
                        "source_json": source_json,
                        "source_name": DatasetProcessor._derive_source_name(source_json, next_task_idx),
                        "sample_idx": int(sample_idx),
                        "gt_score": gt_score,
                        "replay_score": float(index_to_pred[sample_idx]),
                        "row": row,
                    }
                )

            if not candidates:
                if en_print:
                    print(f"Replay source[{next_task_idx}] has no valid pred rows in {pred_path}, skipped.")
                continue

            parsed_sources.append(
                {
                    "task_idx": next_task_idx,
                    "pred_path": pred_path,
                    "source_json": source_json,
                    "source_name": DatasetProcessor._derive_source_name(source_json, next_task_idx),
                    "candidates": candidates,
                }
            )
            next_task_idx += 1

        if not parsed_sources:
            return {}

        total_budget = max(0, int(replay_total_len))
        if total_budget <= 0:
            raise ValueError("replay_total_len must be > 0 when replay is enabled.")

        src_count = len(parsed_sources)
        base = total_budget // src_count
        remainder = total_budget % src_count
        per_source_budget = [base + (1 if i < remainder else 0) for i in range(src_count)]
        if en_print:
            print(
                f"Replay total cap enabled: replay_total_len={total_budget}, "
                f"sources={src_count}, avg~{total_budget/src_count:.2f}/source"
            )

        rng = random.Random(int(seed))
        for source_idx, source_rec in enumerate(parsed_sources):
            task_idx = int(source_rec["task_idx"])
            pred_path = str(source_rec["pred_path"])
            source_json = str(source_rec["source_json"])
            source_name = str(source_rec["source_name"])
            candidates = list(source_rec["candidates"])
            k = min(len(candidates), per_source_budget[source_idx])
            # selected_candidates = DatasetProcessor._select_evenly_spaced_by_target(candidates, k)
            selected_candidates = DatasetProcessor._select_random_candidates(candidates, k, rng)

            loaded_count = 0
            for candidate in selected_candidates:
                row = candidate["row"]
                images = row.get("images")
                messages = row.get("messages", [])

                image_path = str(images[0]).strip()
                gt_score = float(candidate["gt_score"])
                teacher_pred = float(candidate["replay_score"])
                sample_idx = int(candidate["sample_idx"])
                sample_id = f"replay_t{task_idx}_{sample_idx}"
                result[sample_id] = {
                    "image_path": image_path,
                    "sample_index": sample_idx,
                    "target_val": gt_score,
                    "gt_score": gt_score,
                    "replay_score": teacher_pred,
                    "messages": DatasetProcessor._normalize_messages(messages),
                    "is_replay": True,
                    "task_idx": task_idx,
                    "source_idx": task_idx,
                    "source_name": source_name,
                }
                loaded_count += 1

            if en_print:
                print(
                    f"Replay source[{task_idx}] loaded {loaded_count} samples from {pred_path} mapped by {source_json}"
                )

        return result

    def get_dataset(self, split: str, en_print: bool = True) -> Dataset:
        if split not in self.sample_map_by_split:
            available = ", ".join(sorted(self.sample_map_by_split.keys()))
            raise ValueError(f"Requested split '{split}' is not loaded. Available splits: {available}")
        return Dataset(sample_map=self.sample_map_by_split[split], split=split, cfg=self.cfg, en_print=en_print)
