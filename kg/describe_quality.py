from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


QUALITY_PROMPT = """Describe the visual quality of the image and analyze the distortions that are visibly present. Look for evidence such as authentic camera-captured natural degradations, including exposure issues, motion blur, defocus, sensor noise, and poor lighting; synthetic controlled distortions, including blur kernels, injected noise, color or contrast changes, JPEG artifacts, compression, and geometric degradation, with special attention to subtle or mild evidence of these distortions; image-processing and restoration artifacts from enhancement, super-resolution, denoising, deblurring, compression-artifact removal, or hallucinated details; AI-generated image artifacts, including unrealistic textures, inconsistent structures, malformed details, unnatural lighting, and semantic irregularities, etc. Be sensitive to subtle or mild degradation evidence. Describe the distortions in descending order of severity. Limit the description to 96 words."""
DEFAULT_MODEL_NAME_OR_PATH = ""
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DESCRIPTION_DATASETS = {"koniq", "kadid", "pipal", "agiqa"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate visual-quality descriptions for data/*/train.json and data/*/test.json."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(PROJECT_ROOT / "data"),
        help="Root directory containing dataset folders.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated dataset folder names. Defaults to every folder under --data-root.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,test",
        help=(
            "Comma-separated splits to process. Defaults to train,test. "
            "Train descriptions are generated only for koniq, kadid, pipal, and agiqa."
        ),
    )
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_NAME_OR_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="Number of CPU threads used to load and resize images within each generation batch.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=262144,
        help="Resize images whose area exceeds this pixel count, matching training preprocessing. Use <=0 to disable.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate descriptions even if output exists.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Write partial results after this many new descriptions.",
    )
    return parser.parse_args()


def load_model(model_name_or_path: str):
    import torch
    from transformers import AutoProcessor

    if not model_name_or_path:
        raise ValueError("--model_name_or_path must be set to a local Qwen-VL model path or Hugging Face model id.")

    if "qwen3" in model_name_or_path.lower():
        from transformers import Qwen3VLForConditionalGeneration

        model_cls = Qwen3VLForConditionalGeneration
    elif "qwen2.5" in model_name_or_path.lower() or "qwen2_5" in model_name_or_path.lower():
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration
    else:
        raise ValueError(f"Unsupported VL model path/name: {model_name_or_path}")

    model = model_cls.from_pretrained(
        model_name_or_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name_or_path, use_fast=True, trust_remote_code=True)
    set_processor_padding_side(processor, "left")
    return model, processor


def set_processor_padding_side(processor: Any, padding_side: str) -> None:
    if hasattr(processor, "padding_side"):
        processor.padding_side = padding_side
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = padding_side


def apply_processor_max_pixels(processor: Any, max_pixels: Optional[int]) -> None:
    if max_pixels is None:
        return
    max_pixels = int(max_pixels)
    if max_pixels <= 0:
        return
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = max_pixels
    if hasattr(processor, "max_pixels"):
        processor.max_pixels = max_pixels


def iter_split_paths(data_root: Path, datasets: Optional[Sequence[str]], splits: Sequence[str]) -> Iterable[Path]:
    dataset_dirs = [data_root / name for name in datasets] if datasets else sorted(p for p in data_root.iterdir() if p.is_dir())
    for dataset_dir in dataset_dirs:
        for split in splits:
            if split == "train" and dataset_dir.name.lower() not in TRAIN_DESCRIPTION_DATASETS:
                continue
            split_path = dataset_dir / f"{split}.json"
            if split_path.exists():
                yield split_path


def load_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}, got {type(rows).__name__}")
    return rows


def get_image_path(row: Dict[str, Any], source_path: Path, index: int) -> str:
    images = row.get("images")
    if not isinstance(images, list) or len(images) == 0:
        raise ValueError(f"Missing images list in {source_path} at index {index}")
    image_path = str(images[0]).strip()
    if not image_path:
        raise ValueError(f"Empty image path in {source_path} at index {index}")
    return image_path


def load_existing_descriptions(output_path: Path, expected_len: int, overwrite: bool) -> List[Optional[str]]:
    if overwrite or not output_path.exists():
        return [None] * expected_len

    with output_path.open("r", encoding="utf-8") as f:
        existing = json.load(f)
    if not isinstance(existing, list):
        raise ValueError(f"Expected a list in existing output {output_path}")
    if len(existing) != expected_len:
        raise ValueError(
            f"Existing output length mismatch for {output_path}: got {len(existing)}, expected {expected_len}. "
            "Use --overwrite to regenerate it."
        )

    descriptions: List[Optional[str]] = []
    for item in existing:
        if isinstance(item, str) and item.strip():
            descriptions.append(item)
        else:
            descriptions.append(None)
    return descriptions


def save_descriptions(output_path: Path, descriptions: Sequence[Optional[str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [text if text is not None else "" for text in descriptions]
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, output_path)


def build_messages(prompt: str) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def resize_to_max_pixels(image: Any, max_pixels: Optional[int]) -> Any:
    from PIL import Image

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


def load_pil_image(image_path: str, max_pixels: Optional[int]) -> Any:
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    return resize_to_max_pixels(image, max_pixels)


def load_batch_images(image_paths: Sequence[str], max_pixels: Optional[int], num_workers: int) -> List[Any]:
    workers = max(0, int(num_workers))
    if workers <= 1 or len(image_paths) <= 1:
        return [load_pil_image(image_path, max_pixels) for image_path in image_paths]
    workers = min(workers, len(image_paths))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda path: load_pil_image(path, max_pixels), image_paths))


def prepare_inputs(
    processor: Any,
    image_paths: Sequence[str],
    max_pixels: Optional[int],
    num_workers: int,
    prompt: str,
) -> Dict[str, Any]:
    messages_batch = [build_messages(prompt) for _ in image_paths]
    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in messages_batch
    ]
    images = load_batch_images(image_paths, max_pixels, num_workers)
    return processor(text=texts, images=images, padding=True, return_tensors="pt")


def batch_generate(
    model: Any,
    processor: Any,
    image_paths: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_pixels: Optional[int],
    num_workers: int,
    prompt: str,
) -> List[str]:
    import torch

    inputs = prepare_inputs(processor, image_paths, max_pixels, num_workers, prompt)
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        generation_kwargs["temperature"] = float(temperature)
        generation_kwargs["top_p"] = float(top_p)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    input_ids = inputs["input_ids"]
    generated_ids_trimmed = [
        output_ids[len(input_ids[i]) :] for i, output_ids in enumerate(generated_ids)
    ]
    descriptions = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [text.strip() for text in descriptions]


def process_split(
    model: Any,
    processor: Any,
    source_path: Path,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_pixels: Optional[int],
    num_workers: int,
    overwrite: bool,
    save_every: int,
    prompt: str,
) -> Tuple[int, int]:
    rows = load_rows(source_path)
    from tqdm import tqdm

    output_path = source_path.with_name(f"{source_path.stem}_description.json")
    descriptions = load_existing_descriptions(output_path, len(rows), overwrite)

    pending_indices = [idx for idx, text in enumerate(descriptions) if text is None]
    if not pending_indices:
        print(f"[skip] {output_path} already has {len(rows)} descriptions")
        return len(rows), 0

    generated_since_save = 0
    progress = tqdm(total=len(pending_indices), desc=str(source_path), unit="img")
    for start in range(0, len(pending_indices), batch_size):
        batch_indices = pending_indices[start : start + batch_size]
        image_paths = [get_image_path(rows[idx], source_path, idx) for idx in batch_indices]
        batch_descriptions = batch_generate(
            model=model,
            processor=processor,
            image_paths=image_paths,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_pixels=max_pixels,
            num_workers=num_workers,
            prompt=prompt,
        )
        if len(batch_descriptions) != len(batch_indices):
            raise RuntimeError(
                f"Model returned {len(batch_descriptions)} descriptions for {len(batch_indices)} images in {source_path}"
            )

        for idx, text in zip(batch_indices, batch_descriptions):
            descriptions[idx] = text
        generated_since_save += len(batch_indices)
        progress.update(len(batch_indices))

        if generated_since_save >= save_every:
            save_descriptions(output_path, descriptions)
            generated_since_save = 0

    progress.close()
    save_descriptions(output_path, descriptions)
    return len(rows), len(pending_indices)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()] if args.datasets else None
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    split_paths = list(iter_split_paths(data_root, datasets, splits))
    if not split_paths:
        raise FileNotFoundError(f"No split json files found under {data_root} for splits={splits}")

    model, processor = load_model(args.model_name_or_path)
    apply_processor_max_pixels(processor, args.max_pixels)

    total_rows = 0
    total_generated = 0
    for source_path in split_paths:
        rows_count, generated_count = process_split(
            model=model,
            processor=processor,
            source_path=source_path,
            batch_size=max(1, int(args.batch_size)),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            max_pixels=args.max_pixels,
            num_workers=max(0, int(args.num_workers)),
            overwrite=args.overwrite,
            save_every=max(1, int(args.save_every)),
            prompt=QUALITY_PROMPT,
        )
        total_rows += rows_count
        total_generated += generated_count

    print(f"Done. Checked {total_rows} rows and generated {total_generated} descriptions.")


if __name__ == "__main__":
    main()
