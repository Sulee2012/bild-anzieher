import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from hardware import detect

MODEL_ID = "mattmdjaga/segformer_b2_clothes"

LABELS = {
    "Hut": 1,
    "Haare": 2,
    "Brille": 3,
    "Oberteil": 4,
    "Rock": 5,
    "Hose": 6,
    "Kleid": 7,
    "Gürtel": 8,
    "Schuh links": 9,
    "Schuh rechts": 10,
    "Tasche": 16,
    "Schal": 17,
}
DEFAULT = ["Oberteil", "Rock", "Hose", "Kleid", "Gürtel", "Schal"]

_cache = {}


def _load():
    if "model" not in _cache:
        device = detect()["device"]
        _cache["processor"] = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
        _cache["model"] = model.to(device).eval()
        _cache["device"] = device
    return _cache["processor"], _cache["model"], _cache["device"]


def predict(image: Image.Image) -> np.ndarray:
    processor, model, device = _load()
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    up = torch.nn.functional.interpolate(
        logits, size=image.size[::-1], mode="bilinear", align_corners=False
    )
    return up.argmax(dim=1)[0].cpu().numpy()


def make_mask(seg: np.ndarray, names) -> np.ndarray:
    ids = [LABELS[n] for n in names]
    return np.isin(seg, ids)


def overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(image.convert("RGB")).astype(float)
    red = np.array([255.0, 0.0, 0.0])
    arr[mask] = arr[mask] * 0.5 + red * 0.5
    return Image.fromarray(arr.astype("uint8"))


def mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray((mask * 255).astype("uint8"))
