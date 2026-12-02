"""Команда 2: аналіз збережених журналів і одноразова тестова оцінка.

Єдине місце, де завантажується test.

Приклад:
    uv run python analyze.py --data-root ~/data/intel --split split.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from data import CLASSES, IMG_SIZE, SplitDataset, eval_transform, make_eval_loader, read_split
from model import REGIMES, build_model, evaluate, macro_f1
from utils import md_table, sha256_file

RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]
COLORS = {"scratch": "#555555", "frozen": "#1f77b4", "unfreeze": "#d95f02"}
STYLES = {1: "-", 2: "--", 3: ":"}


def fail(msg):
    sys.exit(f"ПОМИЛКА: {msg}")


def verdict(delta: float, R: float) -> str:
    if abs(delta) <= R:
        return "не відрізняється від розкиду: результату немає"
    return ("вартий перевірки, але не доведений (напрям: "
            + ("збільшення" if delta > 0 else "зменшення") + " macro-F1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="split.csv")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--model", default="lab3_model.pt")
    ap.add_argument("--out-dir", default="analysis")
    ap.add_argument("--debug", action="store_true", help="дозволяє інше число епох у журналах")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    result: dict = {}

    # 1. Хеш split.csv ---------------------------------------------------------
    split_sha = sha256_file(args.split)
    logs = {}
    for regime, seed in RUNS:
        p = runs_dir / f"{regime}_seed{seed}" / "run.json"
        if not p.exists():
            fail(f"немає журналу {p}")
        logs[(regime, seed)] = json.loads(p.read_text(encoding="utf-8"))
    hashes = {k: v["split_sha256"] for k, v in logs.items()}
    if len(set(hashes.values())) != 1:
        fail(f"хеш split.csv різний у журналах: {hashes}")
    if set(hashes.values()) != {split_sha}:
        fail("хеш split.csv у журналах не збігається з хешем поточного split.csv. "
             "Перенавчіть усі сім запусків на поточному поділі.")
    if not args.debug:
        for k, v in logs.items():
            if v["settings"]["epochs"] != 8 or len(v["epochs"]) != 8:
                fail(f"запуск {k}: кількість епох не 8")
            if v.get("debug"):
                fail(f"запуск {k} зроблено з --debug")
    print(f"SHA-256 split.csv однаковий у всіх журналах і збігається з поточним: {split_sha}")
    result["split_sha256"] = split_sha

    # 2. Таблиця семи запусків й криві ----------------------------------------
    F = {k: v["val_macro_f1_final"] for k, v in logs.items()}
    rows = []
    for i, (regime, seed) in enumerate(RUNS, 1):
        v = logs[(regime, seed)]
        rows.append([i, regime, seed, f"{v['train_loss_final']:.4f}", f"{v['val_macro_f1_final']:.4f}",
                     f"{v['train_time_s']:.1f}"])
    table7 = md_table(["#", "Режим", "Зерно", "Втрата train, епоха 8", "macro-F1 validation, епоха 8",
                       "Час навчання, с"], rows)
    print("\n=== Сім запусків ===\n" + table7)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for (regime, seed), v in logs.items():
        ep = [e["epoch"] for e in v["epochs"]]
        kw = dict(color=COLORS[regime], linestyle=STYLES[seed], marker="o", ms=3, label=f"{regime}, seed {seed}")
        axes[0].plot(ep, [e["train_loss"] for e in v["epochs"]], **kw)
        axes[1].plot(ep, [e["val_macro_f1"] for e in v["epochs"]], **kw)
    axes[0].set(xlabel="епоха", ylabel="втрата на train", title="Втрата на train")
    axes[1].set(xlabel="епоха", ylabel="macro-F1", title="macro-F1 на validation")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)

    # 3. Розклад ефектів ------------------------------------------------------
    fr = [F[("frozen", s)] for s in (1, 2, 3)]
    un = [F[("unfreeze", s)] for s in (1, 2, 3)]
    F_frozen, F_unf = float(np.mean(fr)), float(np.mean(un))
    R_frozen, R_unf = max(fr) - min(fr), max(un) - min(un)
    R = max(R_frozen, R_unf)
    F_scratch = F[("scratch", 1)]
    d_pre, d_unf = F_frozen - F_scratch, F_unf - F_frozen
    eff_rows = [
        ["F_scratch,1", f"{F_scratch:.4f}"], ["F̄_frozen", f"{F_frozen:.4f}"], ["F̄_unfreeze", f"{F_unf:.4f}"],
        ["R_frozen", f"{R_frozen:.4f}"], ["R_unfreeze", f"{R_unf:.4f}"], ["R = max(R_frozen, R_unfreeze)", f"{R:.4f}"],
        ["Δ_pre = F̄_frozen − F_scratch,1", f"{d_pre:+.4f}"], ["Δ_unf = F̄_unfreeze − F̄_frozen", f"{d_unf:+.4f}"],
        ["Δ_pre + Δ_unf = F̄_unfreeze − F_scratch,1", f"{d_pre + d_unf:+.4f}"],
    ]
    table_eff = md_table(["Величина", "Значення"], eff_rows)
    print("\n=== Розклад ефектів ===\n" + table_eff)
    print(f"Δ_pre: {verdict(d_pre, R)}")
    print(f"Δ_unf: {verdict(d_unf, R)}")
    result["effects"] = {"F_scratch": F_scratch, "F_frozen_mean": F_frozen, "F_unfreeze_mean": F_unf,
                         "R_frozen": R_frozen, "R_unfreeze": R_unf, "R": R, "delta_pre": d_pre,
                         "delta_unf": d_unf, "delta_total": d_pre + d_unf,
                         "verdict_pre": verdict(d_pre, R), "verdict_unf": verdict(d_unf, R)}

    # 4. Перевірка вибору -----------------------------------------------------
    mean_f = {"scratch": F_scratch, "frozen": F_frozen, "unfreeze": F_unf}
    best_regime = max(REGIMES, key=lambda r: mean_f[r])
    cand = [(s, F[(best_regime, s)]) for rr, s in RUNS if rr == best_regime]
    best_seed = max(cand, key=lambda t: (t[1], -t[0]))[0]
    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    meta_ok = (ckpt["regime"] == best_regime and ckpt["seed"] == best_seed
               and list(ckpt["classes"]) == CLASSES and ckpt["img_size"] == IMG_SIZE)
    sel_path = runs_dir / "selection.json"
    sha_note = "selection.json відсутній"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        sha_ok = sel.get("model_file_sha256") == sha256_file(args.model)
        sha_note = "SHA-256 файлу збігається з записаним при виборі" if sha_ok else \
            "SHA-256 файлу НЕ збігається з записаним при виборі"
        meta_ok = meta_ok and sha_ok
    print(f"\nПравило вибору: режим {best_regime}, зерно {best_seed} (F={F[(best_regime, best_seed)]:.4f}). "
          f"lab3_model.pt: regime={ckpt['regime']}, seed={ckpt['seed']}. Відповідає: {meta_ok}. {sha_note}.")
    if not meta_ok:
        fail("lab3_model.pt не відповідає правилу вибору за журналами")
    close_call = abs(d_unf) <= R
    if close_call:
        print("УВАГА: |Δ_unf| ≤ R, отже вибір між frozen і unfreeze визначив шум. Це треба назвати у звіті.")
    result["selection"] = {"regime": best_regime, "seed": best_seed, "val_macro_f1": F[(best_regime, best_seed)],
                           "matches_model_file": bool(meta_ok), "choice_decided_by_noise": bool(close_call)}

    rows_all = read_split(args.split)
    model = build_model("scratch", 0)  # лише архітектура; ваги нижче
    model.load_state_dict(ckpt["state_dict"])
    model.to("cpu").eval()

    # Контроль цілісності: ваги з файлу відтворюють збережені логіти validation
    _, val_loader = make_eval_loader(rows_all, args.data_root, "validation")
    v_logits, v_labels = evaluate(model, val_loader, torch.device("cpu"))
    saved = np.load(runs_dir / f"{best_regime}_seed{best_seed}" / "val_logits.npy")
    agree = float((saved.argmax(1) == v_logits.argmax(1)).mean())
    print(f"Контроль: логіти validation з lab3_model.pt на CPU vs збережені: збіг класів {agree:.4f}, "
          f"макс. |Δ| = {np.abs(saved - v_logits).max():.2e}, macro-F1 на CPU {macro_f1(v_labels, v_logits):.4f}")
    result["val_reproduction"] = {"class_agreement": agree, "max_abs_logit_diff": float(np.abs(saved - v_logits).max())}

    # 5. Test: один раз, на CPU -----------------------------------------------
    test_ds = SplitDataset(rows_all, args.data_root, "test", eval_transform())
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    logits, labels = evaluate(model, test_loader, torch.device("cpu"))
    pred = logits.argmax(1)
    f1_test = macro_f1(labels, logits)
    acc = float((pred == labels).mean())
    n = len(labels)
    se = math.sqrt(acc * (1 - acc) / n)
    f1_val = F[(best_regime, best_seed)]
    print(f"\n=== Test (вибраний запуск {best_regime}, seed {best_seed}) ===")
    print(f"n = {n}; macro-F1 test = {f1_test:.4f}; accuracy = {acc:.4f}; SE = sqrt(p(1-p)/n) = {se:.4f}")
    print(f"macro-F1 validation (епоха 8) = {f1_val:.4f}; test − validation = {f1_test - f1_val:+.4f}")
    result["test"] = {"n": n, "macro_f1": f1_test, "accuracy": acc, "se_accuracy": se,
                      "val_macro_f1_selected": f1_val, "test_minus_val": f1_test - f1_val}

    cm = confusion_matrix(labels, pred, labels=list(range(6)))
    cm_table = md_table(["справжній \\ передбачений", *CLASSES],
                        [[CLASSES[i], *[int(x) for x in cm[i]]] for i in range(6)])
    print("\n=== Матриця плутанини (рядки: справжній клас) ===\n" + cm_table)
    result["confusion_matrix"] = cm.tolist()

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(6), CLASSES)
    ax.set(xlabel="передбачений клас", ylabel="справжній клас", title="Матриця плутанини, test")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # 6. П'ять характерних помилок -------------------------------------------
    pairs = [(int(t), int(p), int(cm[t, p])) for t in range(6) for p in range(6) if t != p and cm[t, p] > 0]
    pairs.sort(key=lambda z: (-z[2], z[0], z[1]))
    picks = [(t, p, c, 0) for t, p, c in pairs[:5]]  # (істинний, передбачений, кількість, номер файлу)
    if len(pairs) < 5:
        need, r = 5 - len(pairs), 1
        while need > 0 and any(c > r for _, _, c in pairs):
            for t, p, c in pairs:
                if need == 0:
                    break
                if c > r:
                    picks.append((t, p, c, r))
                    need -= 1
            r += 1
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    err_rows, err_items = [], []
    for t, p, c, k in picks:
        idxs = [i for i in range(n) if labels[i] == t and pred[i] == p]
        idxs.sort(key=lambda i: test_ds.files[i])  # ім'я як рядок
        i = idxs[k]
        err_rows.append([test_ds.files[i], CLASSES[t], CLASSES[p], f"{probs[i, p]:.4f}", c,
                         "категорія: див. README, розділ 5"])
        err_items.append((test_ds.paths[i], t, p, float(probs[i, p]), test_ds.files[i]))
    err_table = md_table(["Файл", "Справжній клас", "Передбачений клас", "Імовірність передбаченого класу",
                          "Кількість таких помилок у test", "Категорія"], err_rows)
    print("\n=== П'ять характерних помилок ===\n" + err_table)
    result["errors"] = [{"file": r[0], "true": r[1], "pred": r[2], "prob": float(r[3]), "count": r[4]}
                        for r in err_rows]

    if err_items:
        fig, axes = plt.subplots(1, len(err_items), figsize=(3.2 * len(err_items), 3.8))
        axes = np.atleast_1d(axes)
        for ax, (path, t, p, pr, name) in zip(axes, err_items):
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{name}\nсправжній: {CLASSES[t]}\nпередбачено: {CLASSES[p]} ({pr:.2f})", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "five_errors.png", dpi=130)
        plt.close(fig)
    else:
        print("Помилок класифікації на test немає: рисунок п'яти помилок не створено.")

    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "tables.md").write_text("\n\n".join([
        "## Сім запусків", table7, "## Розклад ефектів", table_eff,
        f"Δ_pre: {verdict(d_pre, R)}\n\nΔ_unf: {verdict(d_unf, R)}",
        f"## Test: macro-F1 = {f1_test:.4f}, accuracy = {acc:.4f}, SE = {se:.4f}",
        "## Матриця плутанини", cm_table, "## П'ять помилок", err_table]), encoding="utf-8")
    print(f"\nРезультати записано в {out}/ (results.json, tables.md, curves.png, confusion_matrix.png, five_errors.png)")


if __name__ == "__main__":
    main()
