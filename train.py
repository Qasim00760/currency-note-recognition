"""Fine-tune a pretrained classifier on the AFN/PKR banknote dataset.

Examples:
    python train.py --arch mobilenet_v2                 # held-out evaluation
    python train.py --arch resnet50
    python train.py --arch mobilenet_v2 --full --out models/model.pth
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils.data import class_list, discover, eval_transform, train_transform
from utils.model import build_model, head_parameters, save_checkpoint


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stratified_split(samples, test_frac: float, seed: int):
    """Hold out about test_frac of every class, at least one image each."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)
    train, test = [], []
    for label in sorted(by_label):
        items = by_label[label][:]
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_frac)) if len(items) > 1 else 0
        test += items[:n_test]
        train += items[n_test:]
    return train, test


class NotesDataset(Dataset):
    def __init__(self, samples, classes, transform, max_side: int = 640):
        self.items = []
        index = {c: i for i, c in enumerate(classes)}
        for s in samples:  # decode once, the originals are 3000 px wide
            img = Image.open(s.path).convert("RGB")
            img.thumbnail((max_side, max_side), Image.BILINEAR)
            self.items.append((img, index[s.label]))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        return self.transform(img), y


def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for x, y in loader:
            ps += model(x).argmax(1).tolist()
            ys += y.tolist()
    return ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v2", choices=["mobilenet_v2", "resnet50"])
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4, help="backbone learning rate, the head uses 10x")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full", action="store_true", help="train on every image, no hold-out")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed_all(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    samples = discover(args.data)
    classes = class_list(samples)
    if args.full:
        train_s, test_s = samples, []
    else:
        train_s, test_s = stratified_split(samples, args.test_frac, args.seed)
    print(f"{len(classes)} classes, train {len(train_s)}, test {len(test_s)}")

    train_ds = NotesDataset(train_s, classes, train_transform())
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)

    # Inverse-frequency weights so rare notes (AFN 500 has 2 images) still count.
    counts = Counter(y for _, y in train_ds.items)
    weights = torch.tensor([len(train_ds) / (len(classes) * counts.get(i, 1)) for i in range(len(classes))])
    criterion = nn.CrossEntropyLoss(weight=weights.float(), label_smoothing=0.1)

    model = build_model(args.arch, len(classes))
    head = list(head_parameters(model, args.arch))
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_dl:
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        sched.step()
        row = {"epoch": epoch, "loss": loss_sum / total, "train_acc": correct / total}
        history.append(row)
        print(f"epoch {epoch:2d} loss {row['loss']:.3f} train_acc {row['train_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    metrics = {"arch": args.arch, "epochs": args.epochs, "train_images": len(train_s), "history": history,
               "train_seconds": round(time.time() - t0)}
    if test_s:
        test_dl = DataLoader(NotesDataset(test_s, classes, eval_transform()), batch_size=32)
        ys, ps = evaluate(model, test_dl)
        metrics.update({
            "test_images": len(test_s),
            "test_accuracy": accuracy_score(ys, ps),
            "test_macro_f1": f1_score(ys, ps, average="macro", labels=list(range(len(classes))), zero_division=0),
            "confusion_matrix": confusion_matrix(ys, ps, labels=list(range(len(classes)))).tolist(),
            "classes": classes,
            "errors": [{"file": str(s.path), "true": classes[y], "pred": classes[p]}
                       for s, y, p in zip(test_s, ys, ps) if y != p],
        })
        print(f"test accuracy {metrics['test_accuracy']:.3f}, macro F1 {metrics['test_macro_f1']:.3f}")

    Path("models").mkdir(exist_ok=True)
    tag = "full" if args.full else "holdout"
    Path(f"models/{args.arch}_{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    if args.out:
        save_checkpoint(args.out, model, args.arch, classes, {k: v for k, v in metrics.items() if k != "history"})
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
