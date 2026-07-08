import importlib.util
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from PIL.Image import Image as PILImage


QWEN3_VL_EMBEDDING_2B_MODEL_NAME = os.environ.get("QWEN_EMBEDDING_MODEL", "")
QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM = 2048

SCNN_PRETRAINED_PATH = "pretrained_scnn/scnn.pkl"
SCNN_EMBEDDING_DIM = 256


class Qwen3VLEmbeddingImageEncoder(nn.Module):
    def __init__(self, model_name_or_path: str = QWEN3_VL_EMBEDDING_2B_MODEL_NAME):
        super().__init__()
        self.model_name_or_path = str(model_name_or_path)
        if not self.model_name_or_path:
            raise ValueError(
                "Qwen3-VL-Embedding-2B gate source requires --model_name_or_path to point to a local model directory."
            )
        model_root = Path(self.model_name_or_path)
        if not model_root.is_dir():
            raise FileNotFoundError(
                f"Qwen3-VL-Embedding-2B gate source expects a local model directory at `{self.model_name_or_path}`."
            )
        embedder_script = model_root / "scripts" / "qwen3_vl_embedding.py"
        if not embedder_script.is_file():
            raise FileNotFoundError(
                f"Qwen3-VL-Embedding-2B gate source expects `{embedder_script}` to exist."
            )

        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_local", embedder_script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load Qwen3-VL embedding helper from `{embedder_script}`.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        embedder_cls = getattr(module, "Qwen3VLEmbedder", None)
        if embedder_cls is None:
            raise ImportError(f"`Qwen3VLEmbedder` was not found in `{embedder_script}`.")

        self.embedder = embedder_cls(model_name_or_path=self.model_name_or_path)
        self.embedding_dim = QWEN3_VL_EMBEDDING_2B_DEFAULT_DIM
        model = getattr(self.embedder, "model", None)
        if model is not None and hasattr(model, "eval"):
            model.eval()

    def _move_to_device(self, device: torch.device) -> None:
        del device

    @torch.no_grad()
    def encode_images(self, images: List[PILImage], device: torch.device) -> torch.Tensor:
        if not images:
            return torch.empty(0, self.embedding_dim, device=device, dtype=torch.float32)

        self._move_to_device(device)
        model_inputs = [{"image": image} for image in images]
        embeddings = self.embedder.process(model_inputs)
        if not torch.is_tensor(embeddings):
            embeddings = torch.tensor(embeddings)
        embeddings = embeddings.to(device=device, dtype=torch.float32)
        if embeddings.dim() == 1:
            embeddings = embeddings.unsqueeze(0)
        return embeddings


def _make_scnn_feature_layers() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 48, 3, 1, 1),
        nn.BatchNorm2d(48),
        nn.ReLU(inplace=True),
        nn.Conv2d(48, 48, 3, 2, 1),
        nn.BatchNorm2d(48),
        nn.ReLU(inplace=True),
        nn.Conv2d(48, 64, 3, 1, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, 2, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, 1, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, 2, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, 3, 1, 1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, 3, 1, 1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, 3, 2, 1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
    )


class _SCNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = _make_scnn_feature_layers()
        self.pooling = nn.AvgPool2d(14, 1)
        self.projection = nn.Sequential(
            nn.Conv2d(128, 256, 1, 1, 0),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 1, 1, 0),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(SCNN_EMBEDDING_DIM, 39)

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pooling(x)
        x = self.projection(x)
        return x.view(x.size(0), -1)


def _strip_module_prefix(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict
    cleaned = {}
    for key, value in state_dict.items():
        normalized = str(key)
        if normalized.startswith("module."):
            normalized = normalized[len("module."):]
        cleaned[normalized] = value
    return cleaned


class SCNNImageEncoder(nn.Module):
    def __init__(self, weights_path: str = SCNN_PRETRAINED_PATH):
        super().__init__()
        try:
            from torchvision import transforms
        except ImportError as exc:
            raise ImportError("SCNN gate source requires `torchvision` to be installed.") from exc

        self.weights_path = str(weights_path)
        weights_file = Path(self.weights_path)
        if not weights_file.is_file():
            raise FileNotFoundError(
                f"SCNN gate source requires pretrained weights at `{self.weights_path}`. "
                "Download `scnn.pkl` from the DBCNN-PyTorch repository into `pretrained_scnn/scnn.pkl`."
            )

        self.model = _SCNNBackbone()
        state_obj = torch.load(str(weights_file), map_location="cpu")
        if isinstance(state_obj, dict) and "state_dict" in state_obj and isinstance(state_obj["state_dict"], dict):
            state_obj = state_obj["state_dict"]
        state_dict = _strip_module_prefix(state_obj)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load SCNN pretrained weights cleanly from `{self.weights_path}`. "
                f"missing={missing}, unexpected={unexpected}"
            )

        self.embedding_dim = SCNN_EMBEDDING_DIM
        self._device: Optional[torch.device] = None
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def _move_to_device(self, device: torch.device) -> None:
        if self._device is not None and self._device == device:
            return
        self.model.to(device)
        self._device = device

    def _prepare_images(self, images: List[PILImage]) -> torch.Tensor:
        tensors = []
        for image in images:
            if not isinstance(image, PILImage):
                raise TypeError(
                    f"SCNN gate source expects PIL images in raw_batch, but got type={type(image).__name__}"
                )
            tensors.append(self.transform(image.convert("RGB")))
        return torch.stack(tensors, dim=0)

    @torch.no_grad()
    def encode_images(self, images: List[PILImage], device: torch.device) -> torch.Tensor:
        if not images:
            return torch.empty(0, self.embedding_dim, device=device, dtype=torch.float32)

        self._move_to_device(device)
        batch = self._prepare_images(images).to(device=device, dtype=torch.float32)
        embeddings = self.model.forward_embedding(batch)
        return embeddings.to(device=device, dtype=torch.float32)
