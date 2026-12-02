"""Дані: поділ за процедурою з умови, контроль поділу, Dataset і трансформації."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import md_table

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 160
PARTS = ("train", "validation", "test")
N_TRAIN_PER_CLASS = 200

# Контрольна таблиця з умови: (клас, частина) -> (кількість, сума числових імен)
EXPECTED = {
    ("buildings", "train"): (200, 1_996_761), ("buildings", "validation"): (218, 4_837_323), ("buildings", "test"): (219, 4_837_559),
    ("forest", "train"): (200, 2_032_625), ("forest", "validation"): (237, 5_276_962), ("forest", "test"): (237, 5_291_326),
    ("glacier", "train"): (200, 2_183_923), ("glacier", "validation"): (276, 6_135_652), ("glacier", "test"): (277, 6_157_250),
    ("mountain", "train"): (200, 1_950_345), ("mountain", "validation"): (262, 5_789_535), ("mountain", "test"): (263, 5_849_765),
    ("sea", "train"): (200, 1_987_613), ("sea", "validation"): (255, 5_655_068), ("sea", "test"): (255, 5_668_011),
    ("street", "train"): (200, 1_841_817), ("street", "validation"): (250, 5_541_845), ("street", "test"): (251, 5_547_533),
}
EXPECTED_TOTAL = {"train": (1200, 11_993_084), "validation": (1498, 33_236_385), "test": (1502, 33_351_444)}


# --------------------------------------------------------------------------- шляхи

def resolve_dirs(data_root) -> tuple[Path, Path]:
    """Повертає (seg_train/seg_train, seg_test/seg_test). Підтримує обидві типові вкладеності."""
    root = Path(data_root).expanduser()

    def pick(name: str) -> Path:
        for cand in (root / name / name, root / name):
            if (cand / CLASSES[0]).is_dir():
                return cand
        raise FileNotFoundError(
            f"Не знайдено теку {name}/{name}/<клас> у {root}. "
            f"Вкажіть --data-root на теку, де лежать seg_train і seg_test.")

    return pick("seg_train"), pick("seg_test")


def _list_jpgs(directory: Path) -> list[str]:
    # sorted() за рядками: 0.jpg, 10006.jpg, 1001.jpg, ... (як ImageFolder)
    return sorted(f for f in os.listdir(directory) if f.lower().endswith(".jpg"))


# --------------------------------------------------------------------------- поділ

def build_split(data_root) -> list[dict]:
    train_dir, test_dir = resolve_dirs(data_root)
    rows: list[dict] = []

    rng = np.random.default_rng(0)  # один генератор на всі класи train
    for label in CLASSES:
        files = _list_jpgs(train_dir / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        for i in sorted(int(j) for j in idx[:N_TRAIN_PER_CLASS]):
            rows.append({"file": files[i], "label": label, "part": "train"})

    rng = np.random.default_rng(0)  # новий генератор, один на всі класи seg_test
    for label in CLASSES:
        files = _list_jpgs(test_dir / label)
        n = len(files)
        idx = np.arange(n)
        rng.shuffle(idx)
        cut = n // 2
        for i in sorted(int(j) for j in idx[:cut]):
            rows.append({"file": files[i], "label": label, "part": "validation"})
        for i in sorted(int(j) for j in idx[cut:]):
            rows.append({"file": files[i], "label": label, "part": "test"})

    # Порядок рядків: частина (train, validation, test) -> клас -> ім'я файлу (як рядок)
    rows.sort(key=lambda r: (PARTS.index(r["part"]), CLASSES.index(r["label"]), r["file"]))
    return rows


def write_split(rows: list[dict], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "part"])
        w.writeheader()
        w.writerows(rows)


def read_split(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_split(rows: list[dict]) -> dict:
    """Контроль поділу: 18 клітинок «кількість / сума», підсумки, відсутність перетинів."""
    cells = {}
    for r in rows:
        key = (r["label"], r["part"])
        n, s = cells.get(key, (0, 0))
        cells[key] = (n + 1, s + int(Path(r["file"]).stem))

    table_rows, all_ok = [], True
    for label in CLASSES:
        row = [label]
        for part in PARTS:
            got = cells.get((label, part), (0, 0))
            ok = got == EXPECTED[(label, part)]
            all_ok &= ok
            row.append(f"{got[0]} / {got[1]:,}".replace(",", " ") + (" ✓" if ok else f" ✗ (очікувалось {EXPECTED[(label, part)][0]} / {EXPECTED[(label, part)][1]})"))
        table_rows.append(row)

    total_row = ["Разом"]
    totals = {}
    for part in PARTS:
        n = sum(v[0] for (l, p), v in cells.items() if p == part)
        s = sum(v[1] for (l, p), v in cells.items() if p == part)
        totals[part] = (n, s)
        ok = (n, s) == EXPECTED_TOTAL[part]
        all_ok &= ok
        total_row.append(f"{n} / {s:,}".replace(",", " ") + (" ✓" if ok else " ✗"))
    table_rows.append(total_row)

    sets = {p: {r["file"] for r in rows if r["part"] == p} for p in PARTS}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b])
               for i, a in enumerate(PARTS) for b in PARTS[i + 1:]}
    no_overlap = all(v == 0 for v in overlap.values())
    # імена в наборі унікальні: кожне ім'я має бути лише в одному рядку
    unique_names = len({r["file"] for r in rows}) == len(rows)

    return {
        "all_match": bool(all_ok),
        "no_overlap": bool(no_overlap and unique_names),
        "overlap_sizes": overlap,
        "table_markdown": md_table(["Клас", *PARTS], table_rows),
        "cells": {f"{l}|{p}": list(v) for (l, p), v in cells.items()},
        "totals": {p: list(v) for p, v in totals.items()},
    }


# --------------------------------------------------------------------------- трансформації

def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# --------------------------------------------------------------------------- Dataset і завантажувачі

class SplitDataset(Dataset):
    """Читає зображення лише за рядками split.csv потрібної частини, зберігаючи їхній порядок."""

    def __init__(self, rows, data_root, part: str, transform):
        assert part in PARTS
        train_dir, test_dir = resolve_dirs(data_root)
        base = train_dir if part == "train" else test_dir
        self.part = part
        self.transform = transform
        self.files = [r["file"] for r in rows if r["part"] == part]
        self.labels = [CLASSES.index(r["label"]) for r in rows if r["part"] == part]
        self.paths = [base / r["label"] / r["file"] for r in rows if r["part"] == part]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


def make_train_loader(rows, data_root):
    ds = SplitDataset(rows, data_root, "train", train_transform())
    # Без власного generator/sampler: випадковість бере глобальний генератор PyTorch.
    loader = DataLoader(ds, batch_size=32, shuffle=True, drop_last=False, num_workers=0)
    return ds, loader


def make_eval_loader(rows, data_root, part: str):
    ds = SplitDataset(rows, data_root, part, eval_transform())
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    return ds, loader


def denormalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1)
