import torch
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers import Qwen3VLForConditionalGeneration

from src.continual_lora import (
    ContinualLoRABackbone,
    SharedSpecificContinualLoRABackbone,
)
from src.utils import init_padding_side


def load_qwen25vl_instruct(cfg):
    load_kwargs = {
        "dtype": torch.bfloat16,
        "use_cache": False,
        "attn_implementation": "sdpa",
    }

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_name_or_path,
        **load_kwargs,
    )
    return model


def load_qwen3vl_instruct(cfg):
    load_kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_name_or_path,
        **load_kwargs,
    )
    model.config.use_cache = False
    return model


def _apply_lora_if_enabled(cfg, model):
    if not cfg.use_lora:
        return model

    method = str(getattr(cfg, "cl_method", "single")).strip().lower()
    if method in {"cs_lora", "cs_lora_lwf"}:
        model = SharedSpecificContinualLoRABackbone(model, cfg)
    else:
        model = ContinualLoRABackbone(model, cfg)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    return model


def _apply_max_pixels_if_configured(cfg, processor):
    max_pixels = getattr(cfg, "max_pixels", None)
    if max_pixels is None:
        return

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(max_pixels)

    if hasattr(processor, "max_pixels"):
        processor.max_pixels = int(max_pixels)

    print(f"Set processor max_pixels to {int(max_pixels)}")

def make_backbone(cfg):
    if not getattr(cfg, "model_name_or_path", ""):
        raise ValueError("--model_name_or_path must be set to a local Qwen-VL model path or Hugging Face model id.")

    if "qwen2.5" in cfg.model_name_or_path.lower():
        model = load_qwen25vl_instruct(cfg)
        processor = AutoProcessor.from_pretrained(cfg.model_name_or_path, use_fast=True, trust_remote_code=True)
        hidden_size = model.config.hidden_size
    elif "qwen3" in cfg.model_name_or_path.lower():
        model = load_qwen3vl_instruct(cfg)
        processor = AutoProcessor.from_pretrained(cfg.model_name_or_path, use_fast=True, trust_remote_code=True)
        if hasattr(model.config, "hidden_size"):
            hidden_size = model.config.hidden_size
        elif hasattr(model.config, "text_config") and hasattr(model.config.text_config, "hidden_size"):
            hidden_size = model.config.text_config.hidden_size
        else:
            raise ValueError("Could not infer hidden_size from Qwen3-VL config")
    else:
        raise NotImplementedError

    cfg.hidden_size = hidden_size

    model = _apply_lora_if_enabled(cfg, model)
    _apply_max_pixels_if_configured(cfg, processor)

    init_padding_side(processor, cfg)

    return model, processor
