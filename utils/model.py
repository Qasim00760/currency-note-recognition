"""Model building, checkpoint loading and prediction."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models

from .data import CURRENCY_NAMES, eval_transform, split_label

ARCHS = ("mobilenet_v2", "resnet50")


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.last_channel, num_classes)
        )
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    else:
        raise ValueError(f"Unknown arch {arch!r}, pick one of {ARCHS}")
    return model


def head_parameters(model: nn.Module, arch: str):
    return model.classifier.parameters() if arch == "mobilenet_v2" else model.fc.parameters()


def save_checkpoint(path: str | Path, model: nn.Module, arch: str, classes: list[str], metrics: dict):
    torch.save(
        {"arch": arch, "classes": classes, "state_dict": model.state_dict(), "metrics": metrics},
        path,
    )


def load_checkpoint(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.inference_mode()
def predict(model: nn.Module, classes: list[str], image: Image.Image, top_k: int = 3):
    """Return the top_k predictions as dicts, best first."""
    x = eval_transform()(image).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.topk(min(top_k, len(classes)))
    out = []
    for c, i in zip(conf.tolist(), idx.tolist()):
        currency, value = split_label(classes[i])
        out.append({
            "label": classes[i],
            "currency": currency,
            "currency_name": CURRENCY_NAMES.get(currency, currency),
            "value": value,
            "confidence": c,
        })
    return out
