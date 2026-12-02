"""Команда 1: поділ, перевірки пунктів 1-2, сім запусків, журнали, вибір і lab3_model.pt.

Test тут не завантажується.

Приклад:
    uv run python train.py --data-root ~/data/intel --split split.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import checks
from data import CLASSES, IMG_SIZE, MEAN, STD, check_split, make_eval_loader, make_train_loader, \
    read_split, build_split, write_split, train_transform, eval_transform
from model import (EVAL_MODULES, LR_BACKBONE, LR_HEAD, REGIMES, WEIGHT_DECAY, build_model, device_name,
                   evaluate, macro_f1, make_optimizer, pick_device, set_train_mode, sync)
from utils import git_info, sha256_file, versions

EPOCHS = 8
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]


def run_name(regime: str, seed: int) -> str:
    return f"{regime}_seed{seed}"


def one_run(regime, seed, rows, data_root, device, weights_file, runs_dir: Path, weights_dir: Path,
            split_sha: str, epochs: int, debug: bool) -> dict:
    name = run_name(regime, seed)
    out = runs_dir / name
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(regime, seed, weights_file).to(device)
    optimizer = make_optimizer(model, regime)
    criterion = nn.CrossEntropyLoss()
    train_ds, train_loader = make_train_loader(rows, data_root)
    val_ds, val_loader = make_eval_loader(rows, data_root, "validation")
    assert train_ds.part == "train" and val_ds.part == "validation"  # test тут не використовується

    history, train_time, val_logits = [], 0.0, None
    for epoch in range(1, epochs + 1):
        set_train_mode(model, regime)
        sync(device)
        t0 = time.perf_counter()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)  # L_b до кроку оптимізатора
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        sync(device)
        train_time += time.perf_counter() - t0
        train_loss = running / len(train_ds)

        val_logits, val_labels = evaluate(model, val_loader, device)
        f1 = macro_f1(val_labels, val_logits)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": f1})
        print(f"[{name}] epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_macro_f1={f1:.4f}", flush=True)

    np.save(out / "val_logits.npy", val_logits.astype(np.float32))  # ваги після останньої епохи
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, weights_dir / f"{name}.pt")

    log = {
        "run": name, "regime": regime, "seed": seed, "debug": debug,
        "settings": {
            "epochs": epochs, "optimizer_steps_expected": epochs * int(np.ceil(len(train_ds) / 32)),
            "img_size": IMG_SIZE, "mean": MEAN, "std": STD,
            "train_transform": repr(train_transform()), "eval_transform": repr(eval_transform()),
            "weights": "none (random init)" if regime == "scratch" else
            ("local file: " + str(weights_file) if weights_file else "ResNet18_Weights.IMAGENET1K_V1"),
            "fc": "torch.nn.Linear(512, 6), стандартна ініціалізація",
            "trainable_modules": "all" if regime == "scratch" else
            ("fc" if regime == "frozen" else "layer4, fc"),
            "eval_modules_during_training": list(EVAL_MODULES[regime]),
            "optimizer": "torch.optim.AdamW", "weight_decay": WEIGHT_DECAY,
            "lr_head": LR_HEAD, "lr_layer4": LR_BACKBONE if regime == "unfreeze" else None,
            "optimizer_param_groups": [
                {"name": g.get("name"), "n_params": sum(p.numel() for p in g["params"]),
                 **{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()
                    if k not in ("params", "name")}} for g in optimizer.param_groups],
            "loss": "CrossEntropyLoss() (mean)",
            "bn_momentum": 0.1, "bn_eps": 1e-5,
            "train_loader": {"batch_size": 32, "shuffle": True, "drop_last": False, "num_workers": 0,
                             "generator": None, "sampler": None},
            "eval_loader": {"batch_size": 64, "shuffle": False, "num_workers": 0},
            "lr_scheduler": None, "grad_clip": None, "amp": False, "label_smoothing": 0.0,
            "class_weights": None, "early_stopping": False, "checkpoint_selection": False,
            "classes": CLASSES,
        },
        "git": git_info(),
        "split_sha256": split_sha,
        "versions": versions(),
        "device": device_name(device),
        "epochs": history,
        "val_macro_f1_final": history[-1]["val_macro_f1"],
        "train_loss_final": history[-1]["train_loss"],
        "train_time_s": train_time,
    }
    (out / "run.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return log


def select_and_save(runs_dir: Path, weights_dir: Path, out_path: Path) -> dict | None:
    logs = {}
    for regime, seed in RUNS:
        p = runs_dir / run_name(regime, seed) / "run.json"
        if not p.exists():
            print(f"Вибір пропущено: немає {p}")
            return None
        logs[(regime, seed)] = json.loads(p.read_text(encoding="utf-8"))
    mean_f = {r: float(np.mean([logs[(r, s)]["val_macro_f1_final"] for rr, s in RUNS if rr == r]))
              for r in REGIMES}
    best_regime = max(REGIMES, key=lambda r: mean_f[r])  # за рівності - перший у порядку scratch, frozen, unfreeze
    cand = [(s, logs[(best_regime, s)]["val_macro_f1_final"]) for rr, s in RUNS if rr == best_regime]
    best_seed = max(cand, key=lambda t: (t[1], -t[0]))[0]  # за рівності - менше зерно

    src = weights_dir / f"{run_name(best_regime, best_seed)}.pt"
    if not src.exists():
        sys.exit(f"Немає ваг {src}: їх потрібно зберігати локально до вибору.")
    sd = torch.load(src, map_location="cpu", weights_only=True)
    torch.save({"state_dict": sd, "regime": best_regime, "seed": best_seed,
                "classes": list(CLASSES), "img_size": IMG_SIZE}, out_path)
    sel = {"mean_val_macro_f1_by_regime": mean_f, "selected_regime": best_regime,
           "selected_seed": best_seed,
           "selected_val_macro_f1": logs[(best_regime, best_seed)]["val_macro_f1_final"],
           "model_file": str(out_path), "model_file_sha256": sha256_file(out_path)}
    (runs_dir / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Вибір конфігурації (лише за validation) ===")
    print(json.dumps(sel, indent=2, ensure_ascii=False))
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="тека, де лежать seg_train і seg_test")
    ap.add_argument("--split", default="split.csv")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--weights-dir", default="weights", help="локальні ваги запусків (не комітяться)")
    ap.add_argument("--checks-dir", default="checks")
    ap.add_argument("--prediction", default="PREDICTION_BN.md",
                    help="файл із прогнозом для досліду з BN (має бути заповнений ДО запуску)")
    ap.add_argument("--model-out", default="lab3_model.pt")
    ap.add_argument("--imagenet-weights", default=None,
                    help="необов'язково: локальний файл ваг resnet18 ImageNet (state_dict) замість завантаження")
    ap.add_argument("--force", action="store_true", help="перезапустити вже завершені запуски")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="лише для налагодження (з --debug)")
    ap.add_argument("--debug", action="store_true",
                    help="налагодження: послаблює контроль поділу й дозволяє інше число епох. "
                         "Результати не для звіту.")
    args = ap.parse_args()

    if args.epochs != EPOCHS and not args.debug:
        sys.exit("Кількість епох фіксована (8). Інше значення лише разом з --debug.")

    split_path = Path(args.split)
    if not split_path.exists():
        write_split(build_split(args.data_root), split_path)
        print(f"Поділ побудовано й записано в {split_path}")
    rows = read_split(split_path)
    split_sha = sha256_file(split_path)
    device = pick_device()
    print(f"Пристрій: {device_name(device)}; SHA-256 split.csv: {split_sha}")

    # Перевірки пунктів 1-2
    res = checks.run_all_checks(rows, args.data_root, device, args.imagenet_weights,
                                Path(args.checks_dir), Path(args.prediction), debug=args.debug)
    if not res["all_checks_passed"]:
        sys.exit("\nПеревірки не збіглися з очікуваним: виправте помилку й запустіть знову. "
                 "До семи запусків не переходимо.")
    if res.get("bn_experiment") is None:
        sys.exit("\nДослід із BN пропущено, бо прогноз не записано. Заповніть PREDICTION_BN.md "
                 "(краще закомітити) і запустіть знову.")
    print("\nУсі перевірки збіглися. Переходимо до семи запусків.")

    runs_dir, weights_dir = Path(args.runs_dir), Path(args.weights_dir)
    git = git_info()
    if git["uncommitted_changes"]:
        print("УВАГА: є незакомічені зміни коду; це буде записано в журнали. "
              "Краще закомітити код перед фінальним навчанням.")

    for regime, seed in RUNS:
        if (runs_dir / run_name(regime, seed) / "run.json").exists() and not args.force:
            print(f"[{run_name(regime, seed)}] уже завершений, пропускаю (--force щоб перезапустити)")
            continue
        one_run(regime, seed, rows, args.data_root, device, args.imagenet_weights, runs_dir, weights_dir,
                split_sha, args.epochs, args.debug)

    select_and_save(runs_dir, weights_dir, Path(args.model_out))


if __name__ == "__main__":
    main()
