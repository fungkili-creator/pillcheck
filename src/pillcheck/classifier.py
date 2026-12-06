"""Stage 3 -- classify each pill crop.

Models (plan Section 6.2):
    efficientnet_b0 : ImageNet-pretrained EfficientNet-B0, fine-tuned (main model)
    scratch_cnn     : CNN trained from scratch -- baseline from pill_pipline.ipynb
    (network definitions live in pillcheck/models.py)

Checkpoint format (written by scripts/04_train_classifier.py):
    {"arch", "class_keys", "img_size", "mean", "std", "temperature", "state_dict"}
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .results import Classification

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- image helpers
def letterbox_square(img_rgb: np.ndarray, size: int, fill: int = 0) -> np.ndarray:
    """Resize keeping aspect ratio and pad to a square, so elongated capsules are not squashed."""
    h, w = img_rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.full((size, size, 3), fill, dtype=img_rgb.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


class RandomLowResolution:
    """Down-sample then up-sample, mimicking a small pill crop cut out of a whole-tray photo."""

    def __init__(self, min_side: int = 32, max_side: int = 96, p: float = 0.5):
        self.min_side, self.max_side, self.p = min_side, max_side, p

    def __call__(self, img):  # PIL image in, PIL image out
        if random.random() > self.p:
            return img
        from PIL import Image

        w, h = img.size
        target = random.randint(self.min_side, self.max_side)
        s = target / max(w, h)
        if s >= 1:
            return img
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


class Letterbox:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, img):
        from PIL import Image

        return Image.fromarray(letterbox_square(np.asarray(img.convert("RGB")), self.size))


class RandomColourCast:
    """Random per-channel gain = a white-balance error. ePillID consumer photos show strong casts
    (white tablets photographed as pink, green or brown), so the model must not rely on raw colour."""

    def __init__(self, max_gain: float = 0.2, p: float = 0.6):
        self.max_gain, self.p = max_gain, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        from PIL import Image

        a = np.asarray(img).astype(np.float32)
        gains = 1 + np.random.uniform(-self.max_gain, self.max_gain, 3)
        return Image.fromarray(np.clip(a * gains, 0, 255).astype(np.uint8))


def build_transforms(img_size: int = 224, train: bool = False, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Augmentations from plan Section 6.2: rotation, scaling, blur, brightness, lower resolution,
    plus colour casts (seen in the consumer photos)."""
    from torchvision import transforms as T

    if not train:
        return T.Compose([Letterbox(img_size), T.ToTensor(), T.Normalize(mean, std)])
    return T.Compose([
        Letterbox(img_size),
        T.RandomRotation(180, fill=0),                                     # pills lie at any angle
        T.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),  # scaling / framing
        T.RandomHorizontalFlip(),
        RandomColourCast(),
        T.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.03),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        RandomLowResolution(p=0.4),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


# --------------------------------------------------------------------------- models
def build_model(arch: str, num_classes: int, pretrained: bool = True):
    """See pillcheck.models (imported lazily so this module works without PyTorch)."""
    from .models import build_model as _build

    return _build(arch, num_classes, pretrained)


# --------------------------------------------------------------------------- inference wrappers
def _to_classifications(probs: np.ndarray, class_keys: Sequence[str], k: int = 3,
                        novelty: Optional[np.ndarray] = None,
                        embeddings: Optional[np.ndarray] = None) -> List[Classification]:
    out = []
    for i, p in enumerate(probs):
        order = np.argsort(-p)
        top = [(class_keys[j], float(p[j])) for j in order[:k]]
        second = float(p[order[1]]) if len(order) > 1 else 0.0
        out.append(Classification(class_key=top[0][0], confidence=top[0][1], margin=top[0][1] - second, top_k=top,
                                  novelty=0.0 if novelty is None else float(novelty[i]),
                                  embedding=None if embeddings is None else embeddings[i]))
    return out


class PillClassifier:
    """Loads a checkpoint from scripts/04_train_classifier.py and classifies BGR crops."""

    def __init__(self, checkpoint_path: str, device: Optional[str] = None, batch_size: int = 32):
        import torch

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.class_keys: List[str] = list(ckpt["class_keys"])
        self.arch = ckpt["arch"]
        self.img_size = int(ckpt.get("img_size", 224))
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(self.arch, len(self.class_keys), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)
        self.tf = build_transforms(self.img_size, train=False,
                                   mean=tuple(ckpt.get("mean", IMAGENET_MEAN)), std=tuple(ckpt.get("std", IMAGENET_STD)))
        self.batch_size = batch_size
        p = ckpt.get("prototypes")
        self.prototypes = None if p is None else np.asarray(p, dtype=np.float32)

    def _forward(self, crops_bgr: List[np.ndarray]):
        """-> (probabilities N x C, L2-normalised embeddings N x D)"""
        import torch
        from PIL import Image

        from .models import embed_and_logits

        if not crops_bgr:
            return np.zeros((0, len(self.class_keys)), np.float32), np.zeros((0, 1), np.float32)
        probs, embs = [], []
        with torch.no_grad():
            for i in range(0, len(crops_bgr), self.batch_size):
                batch = torch.stack([self.tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                                     for c in crops_bgr[i:i + self.batch_size]]).to(self.device)
                emb, logits = embed_and_logits(self.model, self.arch, batch)
                probs.append(torch.softmax(logits / self.temperature, dim=1).cpu().numpy())
                embs.append(torch.nn.functional.normalize(emb, dim=1).cpu().numpy())
        return np.concatenate(probs), np.concatenate(embs)

    def predict_proba(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        return self._forward(crops_bgr)[0]

    def embed(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        return self._forward(crops_bgr)[1]

    def novelty(self, embs: np.ndarray) -> Optional[np.ndarray]:
        if self.prototypes is None or len(embs) == 0:
            return None
        return 1.0 - (embs @ self.prototypes.T).max(axis=1)

    def classify(self, crops_bgr: List[np.ndarray]) -> List[Classification]:
        probs, embs = self._forward(crops_bgr)
        return _to_classifications(probs, self.class_keys, novelty=self.novelty(embs), embeddings=embs)


def build_prototypes(clf: "PillClassifier", paths_by_class: dict) -> np.ndarray:
    """Mean L2-normalised embedding of each class's training images (order = clf.class_keys)."""
    protos = []
    for k in clf.class_keys:
        e = clf.embed([cv2.imread(p) for p in paths_by_class[k]]).mean(axis=0)
        protos.append(e / (np.linalg.norm(e) + 1e-9))
    return np.stack(protos).astype(np.float32)


class DemoClassifier:
    """Demo-only stand-in: groups pills by mean colour so the app can be exercised end-to-end
    before the real model is trained. Its 'drug names' are fictional and clearly labelled."""

    PALETTE = {  # class_key -> (name, reference RGB)
        "demo_white": ("DEMO white tablet", (235, 235, 230)),
        "demo_yellow": ("DEMO yellow tablet", (230, 200, 60)),
        "demo_orange": ("DEMO orange tablet", (235, 130, 40)),
        "demo_pink": ("DEMO pink tablet", (230, 140, 170)),
        "demo_blue": ("DEMO blue tablet", (80, 120, 210)),
        "demo_red": ("DEMO red capsule", (190, 40, 40)),
        "demo_green": ("DEMO green capsule", (70, 160, 90)),
    }

    def __init__(self):
        self.class_keys = list(self.PALETTE)
        self._ref = np.array([v[1] for v in self.PALETTE.values()], dtype=np.float32)

    def predict_proba(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        probs = []
        for c in crops_bgr:
            h, w = c.shape[:2]
            centre = c[h // 4: 3 * h // 4 or 1, w // 4: 3 * w // 4 or 1]
            rgb = cv2.cvtColor(centre, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
            mean = np.median(rgb, axis=0)
            d = np.linalg.norm(self._ref - mean, axis=1)
            logits = -d / 25.0
            e = np.exp(logits - logits.max())
            probs.append(e / e.sum())
        return np.array(probs, dtype=np.float32).reshape(-1, len(self.class_keys))

    def classify(self, crops_bgr: List[np.ndarray]) -> List[Classification]:
        return _to_classifications(self.predict_proba(crops_bgr), self.class_keys)

    @classmethod
    def lookup_table(cls):
        import pandas as pd

        return pd.DataFrame([
            {"class_key": k, "drug_name": v[0], "active_ingredient": "(demo -- not a real drug)", "strength": ""}
            for k, v in cls.PALETTE.items()
        ])
