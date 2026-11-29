"""Dataset discovery, label mapping and image transforms."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
from torchvision import transforms

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CURRENCY_NAMES = {"Afghani": "Afghan Afghani (AFN)", "PKR": "Pakistani Rupee (PKR)"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str  # e.g. "PKR_500"
    side: str  # "Front" or "Back"


def label_name(currency: str, value: str) -> str:
    return f"{currency}_{value}"


def split_label(label: str) -> tuple[str, int]:
    currency, value = label.rsplit("_", 1)
    return currency, int(value)


def discover(root: str | Path) -> list[Sample]:
    """Read dataset/<Currency>/<Value>/<Front|Back>/*.jpg into samples.

    The label comes from the folder names, so the mapping cannot drift from
    the files on disk.
    """
    root = Path(root)
    samples = []
    for currency_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for value_dir in sorted(p for p in currency_dir.iterdir() if p.is_dir()):
            label = label_name(currency_dir.name, value_dir.name)
            for f in sorted(value_dir.rglob("*")):
                if f.suffix.lower() in IMAGE_EXTS:
                    side = f.parent.name if f.parent != value_dir else "Unknown"
                    samples.append(Sample(f, label, side))
    if not samples:
        raise FileNotFoundError(f"No images found under {root}")
    return samples


def class_list(samples: list[Sample]) -> list[str]:
    """Classes sorted by currency, then numeric value."""
    labels = {s.label for s in samples}
    return sorted(labels, key=lambda l: (split_label(l)[0], split_label(l)[1]))


def letterbox(img: Image.Image, size: int = IMAGE_SIZE, fill=(128, 128, 128)) -> Image.Image:
    """Fit the whole note into a square canvas without squashing it."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((size, size), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


class RandomPlacement:
    """Place the note at a random scale and position on a random background.

    The scans are tightly cropped, while phone photos show the note smaller
    and off centre. This closes part of that gap.
    """

    def __init__(self, size: int = IMAGE_SIZE, scale=(0.55, 1.0)):
        self.size = size
        self.scale = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        img = ImageOps.exif_transpose(img).convert("RGB")
        s = random.uniform(*self.scale)
        img.thumbnail((int(self.size * s), int(self.size * s)), Image.BILINEAR)
        fill = tuple(random.randint(0, 255) for _ in range(3))
        canvas = Image.new("RGB", (self.size, self.size), fill)
        x = random.randint(0, self.size - img.width)
        y = random.randint(0, self.size - img.height)
        canvas.paste(img, (x, y))
        return canvas


def train_transform():
    return transforms.Compose([
        RandomPlacement(),
        transforms.RandomApply([transforms.RandomRotation(15, fill=128)], p=0.7),
        transforms.RandomPerspective(distortion_scale=0.25, p=0.5, fill=128),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Lambda(letterbox),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
