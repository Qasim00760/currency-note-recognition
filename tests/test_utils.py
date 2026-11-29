from pathlib import Path

import torch
from PIL import Image

from train import stratified_split
from utils.data import class_list, discover, eval_transform, letterbox, split_label, train_transform
from utils.model import build_model, predict

DATA = Path(__file__).resolve().parents[1] / "dataset"


def test_discover_finds_all_13_classes():
    samples = discover(DATA)
    classes = class_list(samples)
    assert len(classes) == 13
    assert classes[0] == "Afghani_10" and classes[-1] == "PKR_5000"


def test_label_comes_from_folders():
    for s in discover(DATA):
        currency, value = split_label(s.label)
        assert s.path.parts[-4] == currency
        assert s.path.parts[-3] == str(value)


def test_classes_sorted_by_numeric_value():
    classes = class_list(discover(DATA))
    pkr = [split_label(c)[1] for c in classes if c.startswith("PKR")]
    assert pkr == sorted(pkr)


def test_split_has_no_overlap_and_covers_every_class():
    samples = discover(DATA)
    train, test = stratified_split(samples, 0.25, 42)
    assert not {s.path for s in train} & {s.path for s in test}
    assert len(train) + len(test) == len(samples)
    assert {s.label for s in test} == {s.label for s in samples}


def test_letterbox_keeps_aspect_and_size():
    img = Image.new("RGB", (3000, 1150), (255, 0, 0))
    out = letterbox(img)
    assert out.size == (224, 224)
    assert out.getpixel((112, 2)) == (128, 128, 128)  # padding
    assert out.getpixel((112, 112)) == (255, 0, 0)  # note


def test_transforms_output_shape():
    img = Image.new("RGB", (900, 400), (10, 200, 30))
    assert train_transform()(img).shape == (3, 224, 224)
    assert eval_transform()(img).shape == (3, 224, 224)


def test_predict_returns_sorted_top3():
    classes = class_list(discover(DATA))
    torch.manual_seed(0)
    model = build_model("mobilenet_v2", len(classes), pretrained=False).eval()
    preds = predict(model, classes, Image.new("RGB", (600, 250)), top_k=3)
    assert len(preds) == 3
    confs = [p["confidence"] for p in preds]
    assert confs == sorted(confs, reverse=True)
    assert {"currency", "value", "currency_name"} <= preds[0].keys()
