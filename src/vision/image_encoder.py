"""SigLIP encoder shared by the offline indexer (images) and online retrieval (text + images).
Outputs are L2-normalized float32 numpy arrays of shape (N, 768)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

try:
    from config import settings
except ImportError:  # running outside repo root
    settings = None

MODEL_ID = getattr(settings, "SIGLIP_MODEL_NAME", "google/siglip-base-patch16-256")
TEXT_MAX_LEN = 64  # SigLIP was trained with padding="max_length"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_processor = None


def _load():
    global _model, _processor
    if _model is None:
        dtype = torch.float16 if _device == "cuda" else torch.float32
        _model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(_device).eval()
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
    return _model, _processor


def _as_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output  # newer transformers versions


def _normalize(t: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy().astype("float32")


@torch.no_grad()
def encode_images(images: list[Image.Image]) -> np.ndarray:
    model, proc = _load()
    inputs = proc(images=[im.convert("RGB") for im in images], return_tensors="pt")
    inputs = {k: v.to(_device, model.dtype) for k, v in inputs.items()}
    return _normalize(_as_tensor(model.get_image_features(**inputs)))


@torch.no_grad()
def encode_texts(texts: list[str]) -> np.ndarray:
    model, proc = _load()
    inputs = proc(text=texts, padding="max_length", max_length=TEXT_MAX_LEN,
                  truncation=True, return_tensors="pt").to(_device)
    return _normalize(_as_tensor(model.get_text_features(**inputs)))
