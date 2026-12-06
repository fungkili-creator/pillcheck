"""Network definitions (needs PyTorch). Kept separate so the app/verification code imports without torch."""
from __future__ import annotations

import torch.nn as nn


class ScratchCNN(nn.Module):
    """Baseline CNN trained from scratch (plan Section 6.2): 4 conv blocks (two 3x3 conv + BN +
    ReLU, then max-pool), global average pooling, dropout and a linear layer.

    Note: pill_pipeline.ipynb (Assignment 2) used classical image processing -- k-NN on L*a*b*
    colour plus shape -- not a CNN. That approach is ported as pillcheck.classical.ColourShapeKNN
    and compared alongside this network.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


# Same ImageNet weights as torchvision's IMAGENET1K_V1 (torchvision ported them from this file),
# hosted on GitHub. Used when download.pytorch.org is unreachable, or set PILLCHECK_EFFNET_WEIGHTS
# to a local copy of either file.
TIMM_EFFNET_B0_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
                      "v0.1-weights/efficientnet_b0_ra-3dd342df.pth")


def _load_imagenet_effnet_b0(model: nn.Module) -> None:
    import os

    import torch

    local = os.environ.get("PILLCHECK_EFFNET_WEIGHTS")
    try:
        if local:
            src = torch.load(local, map_location="cpu")
        else:
            from torchvision.models import EfficientNet_B0_Weights

            src = EfficientNet_B0_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
    except Exception as e:  # blocked network -> GitHub mirror
        print(f"torchvision weights unavailable ({type(e).__name__}); using GitHub copy")
        src = torch.hub.load_state_dict_from_url(TIMM_EFFNET_B0_URL, map_location="cpu", progress=True)
    dst = model.state_dict()
    if set(src) == set(dst):
        model.load_state_dict(src)
        return
    # timm-format file: identical tensors in identical order, different names -> map by position
    s = [(k, v) for k, v in src.items() if not k.endswith("num_batches_tracked")]
    d = [k for k in dst if not k.endswith("num_batches_tracked")]
    if len(s) != len(d) or any(v.shape != dst[k].shape or ks.rsplit(".", 1)[-1] != k.rsplit(".", 1)[-1]
                               for (ks, v), k in zip(s, d)):
        raise RuntimeError("EfficientNet-B0 weight file does not match the torchvision layout")
    model.load_state_dict({k: v for (_, v), k in zip(s, d)}, strict=False)


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        from torchvision.models import efficientnet_b0

        model = efficientnet_b0(weights=None)
        if pretrained:
            _load_imagenet_effnet_b0(model)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, num_classes))
        return model
    if arch == "scratch_cnn":
        return ScratchCNN(num_classes)
    raise ValueError(f"unknown arch {arch!r} (use efficientnet_b0 or scratch_cnn)")


def backbone_parameters(model: nn.Module, arch: str):
    """Parameters frozen during warm-up epochs, when only the new classification head trains."""
    if arch == "efficientnet_b0":
        return list(model.features.parameters())
    return []


def embed_and_logits(model: nn.Module, arch: str, x):
    """Return (penultimate embedding, logits) in one pass -- used for the novelty score."""
    import torch

    if arch == "efficientnet_b0":
        emb = torch.flatten(model.avgpool(model.features(x)), 1)
        return emb, model.classifier(emb)
    if arch == "scratch_cnn":
        emb = torch.flatten(model.pool(model.features(x)), 1)
        return emb, model.head(emb)
    raise ValueError(arch)
