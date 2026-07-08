from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.gate_embedding import (
    QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM,
    SCNN_EMBEDDING_DIM,
    Qwen3VLEmbeddingImageEncoder,
    SCNNImageEncoder,
)


IMAGE_GATE_SOURCES = {"qwen3_vl_embedding_2b", "scnn"}


def is_image_gate_source(source_name: str) -> bool:
    return str(source_name).strip().lower() in IMAGE_GATE_SOURCES


def image_gate_feature_dim(source_name: str) -> int:
    normalized = str(source_name).strip().lower()
    if normalized == "qwen3_vl_embedding_2b":
        return QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM
    if normalized == "scnn":
        return SCNN_EMBEDDING_DIM
    raise ValueError(f"Unsupported image gate source `{normalized}`")


def make_image_gate_encoder(source_name: str) -> nn.Module:
    normalized = str(source_name).strip().lower()
    if normalized == "qwen3_vl_embedding_2b":
        return Qwen3VLEmbeddingImageEncoder()
    if normalized == "scnn":
        return SCNNImageEncoder()
    raise ValueError(f"Unsupported image gate source `{normalized}`")


def build_gate_mlp(input_dim: int, num_classes: int) -> nn.Module:
    gate_hidden = max(1, int(input_dim))
    return nn.Sequential(
        nn.Linear(int(input_dim), gate_hidden, bias=False, dtype=torch.float32),
        nn.GELU(),
        nn.Linear(gate_hidden, int(num_classes), bias=False, dtype=torch.float32),
    )


class ImageGateClassifier(nn.Module):
    def __init__(self, source_name: str, num_classes: int):
        super().__init__()
        self.source_name = str(source_name).strip().lower()
        self.encoder = make_image_gate_encoder(self.source_name)
        self.embedding_dim = int(getattr(self.encoder, "embedding_dim", image_gate_feature_dim(self.source_name)))
        self.gate_mlp = build_gate_mlp(self.embedding_dim, int(num_classes))

    def forward(self, images: List[object], device: torch.device) -> Dict[str, torch.Tensor]:
        features = self.encoder.encode_images(images, device=device)
        gate_logits = self.gate_mlp(features.to(device=device, dtype=torch.float32))
        gate_values = torch.softmax(gate_logits, dim=-1)
        return {"gate_logits": gate_logits, "gate_values": gate_values}

    def export_gate_state(self) -> Dict[str, object]:
        return {
            "gate_sources": {
                self.source_name: {
                    "state_dict": {k: v.detach().cpu() for k, v in self.gate_mlp.state_dict().items()},
                }
            },
        }

    def load_gate_state(self, state: Dict[str, object], source_name: Optional[str] = None) -> None:
        source = self.source_name if source_name is None else str(source_name).strip().lower()
        state_dict = state["gate_sources"][source]["state_dict"]
        self.gate_mlp.load_state_dict(state_dict)
