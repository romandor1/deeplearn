"""Створює СИНТЕТИЧНИЙ набір тієї самої структури, що й Intel Image Classification
(лише для репетиції коду; контрольні числа поділу на ньому не збігаються).

    uv run python tools/fake_dataset.py fake_data
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
N_TRAIN = [2191, 2271, 2404, 2512, 2274, 2382]
N_TEST = [437, 474, 553, 525, 510, 501]
BASE = [(180, 90, 60), (40, 140, 50), (200, 220, 240), (120, 110, 100), (50, 90, 200), (110, 110, 120)]

root = Path(sys.argv[1] if len(sys.argv) > 1 else "fake_data")
rng = np.random.default_rng(123)
total = sum(N_TRAIN) + sum(N_TEST)
names = iter(rng.choice(25000, size=total, replace=False).tolist())
for split, counts in (("seg_train", N_TRAIN), ("seg_test", N_TEST)):
    for c, n, col in zip(CLASSES, counts, BASE):
        d = root / split / split / c
        d.mkdir(parents=True, exist_ok=True)
        for k in range(n):
            h = 113 if k % 400 == 0 else 150  # кілька «низьких» зображень, як у справжньому наборі
            arr = np.clip(np.array(col) + rng.normal(0, 25, size=(h, 150, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(d / f"{next(names)}.jpg", quality=80)
print("Готово:", root)
