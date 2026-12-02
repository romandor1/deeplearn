"""Перевірки пунктів 1-2 з умови. Викликаються з train.py до семи запусків."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from data import CLASSES, check_split, denormalize, make_train_loader
from model import (EVAL_MODULES, REGIMES, TOP_MODULES, build_model, make_optimizer,
                   set_train_mode)
from utils import md_table, sha256_file

EXPECTED_TOTAL_PARAMS = 11_179_590
EXPECTED_TRAINABLE = {"scratch": 11_179_590, "frozen": 3_078, "unfreeze": 8_396_806}
EXPECTED_GROUPS = {
    "scratch": [11_179_590],
    "frozen": [3_078],
    "unfreeze": [3_078, 8_393_728],
}
PREDICTION_MARKER = "<<ЗАПОВНІТЬ>>"
STAT_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def _n(params) -> int:
    return sum(p.numel() for p in params)


# --------------------------------------------------------------------------- 1. до навчання

def batch_figure(rows, data_root, out_path) -> None:
    """16 перших зображень навчального батча: після аугментацій, з оберненим нормуванням."""
    torch.manual_seed(1)
    _, loader = make_train_loader(rows, data_root)
    x, y = next(iter(loader))
    imgs = denormalize(x[:16])
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.8))
    for ax, img, lab in zip(axes.ravel(), imgs, y[:16]):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(f"{int(lab)}: {CLASSES[int(lab)]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Перші 16 зображень навчального батча (після аугментацій)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def initial_losses(rows, data_root, device, weights_file) -> dict:
    """Втрата на першому батчі до жодного кроку оптимізатора (scratch і frozen, зерно 1)."""
    out = {"ln6": math.log(len(CLASSES))}
    for regime in ("scratch", "frozen"):
        model = build_model(regime, 1, weights_file).to(device)
        make_optimizer(model, regime)
        _, loader = make_train_loader(rows, data_root)
        set_train_mode(model, regime)
        x, y = next(iter(loader))
        with torch.no_grad():
            loss = nn.CrossEntropyLoss()(model(x.to(device)), y.to(device)).item()
        out[regime] = {"L0": loss, "diff_from_ln6": loss - out["ln6"]}
        del model  # цей екземпляр далі не використовується (BN-статистики оновлено)
    return out


# --------------------------------------------------------------------------- 2. режими

def parameter_report(device, weights_file) -> dict:
    report = {}
    for regime in REGIMES:
        model = build_model(regime, 1, weights_file).to(device)
        opt = make_optimizer(model, regime)
        total = _n(model.parameters())
        trainable = _n(p for p in model.parameters() if p.requires_grad)
        groups = [{"name": g.get("name"), "params": _n(g["params"]), "lr": g["lr"],
                   "weight_decay": g["weight_decay"]} for g in opt.param_groups]
        frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
        frozen_in_opt = sum(1 for g in opt.param_groups for p in g["params"] if id(p) in frozen_ids)
        ok = (total == EXPECTED_TOTAL_PARAMS
              and trainable == EXPECTED_TRAINABLE[regime]
              and [g["params"] for g in groups] == EXPECTED_GROUPS[regime]
              and frozen_in_opt == 0
              and all(g["weight_decay"] == 1e-4 for g in groups))
        report[regime] = {"total": total, "trainable": trainable, "groups": groups,
                          "frozen_params_in_optimizer": frozen_in_opt, "matches_expected": bool(ok)}
        del model
    return report


def _top_keys(sd_keys, module: str):
    params, stats = [], []
    for k in sd_keys:
        if k.split(".")[0] != module:
            continue
        (stats if k.split(".")[-1] in STAT_SUFFIXES else params).append(k)
    return params, stats


def change_check(rows, data_root, device, weights_file, regime: str, use_set_train_mode: bool,
                 n_steps: int = 5) -> dict:
    """5 кроків оптимізатора на перших 5 батчах; що змінилося в кожному модулі верхнього рівня."""
    model = build_model(regime, 1, weights_file).to(device)
    opt = make_optimizer(model, regime)
    _, loader = make_train_loader(rows, data_root)
    crit = nn.CrossEntropyLoss()

    before = {k: v.detach().cpu().clone() for k, v in copy.deepcopy(model.state_dict()).items()}
    if use_set_train_mode:
        set_train_mode(model, regime)
    else:
        model.train()
    losses = []
    for step, (x, y) in enumerate(loader):
        if step >= n_steps:
            break
        opt.zero_grad()
        loss = crit(model(x.to(device)), y.to(device))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    after = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    frozen_modules = set(EVAL_MODULES[regime])
    table = []
    for module in TOP_MODULES:
        pkeys, skeys = _top_keys(before.keys(), module)
        p_changed = any(not torch.equal(before[k], after[k]) for k in pkeys)
        has_bn = len(skeys) > 0
        s_changed = any(not torch.equal(before[k], after[k]) for k in skeys) if has_bn else None
        if module in frozen_modules:
            expected = (not p_changed) and (not s_changed)
        else:
            expected = p_changed and (s_changed if has_bn else True)
        table.append({"module": module, "params_changed": p_changed,
                      "bn_stats_changed": s_changed, "matches_expected": bool(expected)})

    key = "layer1.0.bn1"
    max_change = {
        "running_mean": float((after[f"{key}.running_mean"] - before[f"{key}.running_mean"]).abs().max()),
        "running_var": float((after[f"{key}.running_var"] - before[f"{key}.running_var"]).abs().max()),
    }
    return {"regime": regime, "set_train_mode": use_set_train_mode, "losses": losses,
            "modules": table, "all_match_expected": all(r["matches_expected"] for r in table),
            "layer1.0.bn1_max_abs_change": max_change}


def _yn(v):
    return "немає BN" if v is None else ("так" if v else "ні")


def change_table_md(res: dict) -> str:
    rows = [[res["regime"], r["module"], _yn(r["params_changed"]), _yn(r["bn_stats_changed"]),
             "так" if r["matches_expected"] else "ні"] for r in res["modules"]]
    return md_table(["Режим", "Модуль", "Параметри змінилися", "Ковзні статистики BN змінилися",
                     "Збігається з очікуваним"], rows)


# --------------------------------------------------------------------------- все разом

def prediction_ok(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Немає файлу {path}. Створіть його (шаблон PREDICTION_BN.md) і запишіть прогноз ДО запуску."
    text = path.read_text(encoding="utf-8")
    if PREDICTION_MARKER in text:
        return False, f"У {path} лишився маркер {PREDICTION_MARKER}: заповніть прогноз перед запуском досліду."
    return True, ""


def run_all_checks(rows, data_root, device, weights_file, out_dir: Path, prediction_path: Path,
                   debug: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    split = check_split(rows)
    res["split"] = split
    print("\n=== Контроль поділу ===")
    print(split["table_markdown"])
    print(f"Усі 18 клітинок і підсумки збігаються: {split['all_match']}; "
          f"перетинів між частинами немає: {split['no_overlap']} {split['overlap_sizes']}")

    batch_figure(rows, data_root, out_dir / "batch_after_transforms.png")
    print(f"Рисунок батча збережено: {out_dir / 'batch_after_transforms.png'}")

    res["initial_loss"] = initial_losses(rows, data_root, device, weights_file)
    print("\n=== Початкова втрата (до жодного кроку) ===")
    print(json.dumps(res["initial_loss"], indent=2))

    res["parameters"] = parameter_report(device, weights_file)
    print("\n=== Параметри й групи оптимізатора ===")
    for regime, r in res["parameters"].items():
        print(regime, json.dumps(r))

    res["changes"] = {}
    for regime in ("frozen", "unfreeze"):
        r = change_check(rows, data_root, device, weights_file, regime, use_set_train_mode=True)
        res["changes"][regime] = r
        print(f"\n=== Що змінюється ({regime}, set_train_mode) ===")
        print(change_table_md(r))

    must_pass = (split["all_match"] or debug) and split["no_overlap"] \
        and all(r["matches_expected"] for r in res["parameters"].values()) \
        and all(r["all_match_expected"] for r in res["changes"].values())
    res["all_checks_passed"] = bool(must_pass)

    # Дослід із навмисною помилкою: тільки після того, як прогноз записано
    ok, msg = prediction_ok(prediction_path)
    if not ok and not debug:
        res["bn_experiment"] = None
        res["bn_experiment_skipped_reason"] = msg
        print("\n" + msg)
    else:
        res["bn_prediction_sha256"] = sha256_file(prediction_path) if prediction_path.exists() else None
        r = change_check(rows, data_root, device, weights_file, "frozen", use_set_train_mode=False)
        res["bn_experiment"] = r
        print("\n=== Дослід із навмисною помилкою (frozen, звичайний model.train()) ===")
        print(change_table_md(r))
        print("Макс. абсолютна зміна в layer1.0.bn1:", r["layer1.0.bn1_max_abs_change"])

    (out_dir / "checks_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "checks_tables.md").write_text(
        "## Контроль поділу\n\n" + split["table_markdown"] + "\n\n## Що змінюється (set_train_mode)\n\n"
        + "\n\n".join(change_table_md(r) for r in res["changes"].values())
        + ("\n\n## Дослід із навмисною помилкою (frozen, model.train())\n\n" + change_table_md(res["bn_experiment"])
           if res.get("bn_experiment") else ""), encoding="utf-8")
    return res
