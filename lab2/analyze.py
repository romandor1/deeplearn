"""ЛР2, пункти 2-4: аналіз порогів зі збережених прогнозів, без навчання й без CSV.

    uv run python analyze.py --saved results --out analysis --readme README.md

Пише в --out:
    thresholds_validation.csv   повна таблиця кандидатів (поріг, TP, FP, FN, TN, C)
    threshold.json              зафіксований поріг t* (і його точне шістнадцяткове значення)
    pr_curve_validation.png, roc_curve_validation.png, cost_validation.png
    checks/check_{A,B,C}.csv    перевірка пошуку на малих наборах
    test_errors.csv             усі FP і FN на test; errors_first5.csv - таблиця для звіту
    summary.json                усі числа звіту
    report.md                   усі таблиці звіту
Якщо задано --readme, таблиці підставляються в README між мітками <!-- AUTO:имя --> ... <!-- /AUTO:имя -->.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from checks import checks_markdown, run_checks, save_checks  # noqa: E402
from thresholds import candidate_table, confusion, precision_recall, row_dict, select_threshold  # noqa: E402

STANDARD_T = 0.5


def load_predictions(directory: Path) -> dict[str, np.ndarray]:
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def num(x: float | None, digits: int = 4) -> str:
    """Округлення лише для відображення; кома як десятковий роздільник."""
    if x is None:
        return "не визначено"
    return f"{x:.{digits}f}".replace(".", ",")


def thr(t: float) -> str:
    return "+inf" if np.isinf(t) else f"{t:.9g}".replace(".", ",")


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


# ---------- пункт 1: опис поділу ----------
def split_section(saved: dict[str, np.ndarray]) -> tuple[str, list[dict]]:
    rows = []
    for name, ua in (("train", "train"), ("validation", "validation"), ("test", "test")):
        y = saved[f"{name}_y"]
        p = int(np.count_nonzero(y == 1))
        rows.append({"split": ua, "n": len(y), "fraud": p, "fraction": p / len(y)})
    df = pd.DataFrame(
        {
            "Частина": [r["split"] for r in rows],
            "Об'єктів": [r["n"] for r in rows],
            "Шахрайських": [r["fraud"] for r in rows],
            "Частка шахрайських": [f"{num(100 * r['fraction'], 4)} %" for r in rows],
        }
    )
    ids = np.concatenate([saved[f"{n}_row_ids"] for n in ("train", "validation", "test")])
    assert len(np.unique(ids)) == len(ids), "Частини поділу перетинаються"
    return md_table(df), rows


# ---------- пункт 2: криві ----------
def plot_curves(y: np.ndarray, s: np.ndarray, points: dict[str, dict], out: Path) -> dict:
    auc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    base = float(np.mean(y == 1))

    prec, rec, _ = precision_recall_curve(y, s)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=1.5, label=f"модель (AP = {ap:.4f})")
    ax.axhline(base, ls="--", c="grey", lw=1, label=f"частка шахрайств = {base:.4f}")
    for label, (row, marker) in points.items():
        p, r = precision_recall(row["TP"], row["FP"], row["FN"])
        if p is not None:
            ax.plot(r, p, marker, ms=9, label=f"{label}: P={p:.3f}, R={r:.3f}")
    ax.set(xlabel="Повнота (recall)", ylabel="Точність (precision)", xlim=(0, 1.01), ylim=(0, 1.02),
           title="PR-крива, validation")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "pr_curve_validation.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, s)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, xmax in zip(axes, (1.0, 0.01)):
        ax.plot(fpr, tpr, lw=1.5, label=f"модель (ROC-AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
        for label, (row, marker) in points.items():
            f = row["FP"] / (row["FP"] + row["TN"])
            t = row["TP"] / (row["TP"] + row["FN"])
            ax.plot(f, t, marker, ms=9, label=f"{label}: FPR={f:.5f}, TPR={t:.3f}")
        ax.set(xlabel="FPR = FP / (FP + TN)", ylabel="TPR = повнота", xlim=(0, xmax), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    axes[0].set_title("ROC-крива, validation")
    axes[1].set_title("Те саме, FPR ≤ 0,01")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curve_validation.png", dpi=150)
    plt.close(fig)
    return {"roc_auc": auc, "average_precision": ap, "base_rate": base}


def plot_cost(table: pd.DataFrame, t_star: float, out: Path) -> None:
    finite = table[np.isfinite(table["threshold"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(finite["threshold"], finite["C"], where="post", lw=1.2)
    ax.axvline(STANDARD_T, c="grey", ls="--", lw=1, label="t = 0,5")
    if np.isfinite(t_star):
        ax.axvline(t_star, c="red", ls="--", lw=1, label=f"t* = {t_star:.4g}")
    ax.axhline(table["C"].iloc[0], c="black", ls=":", lw=1, label="+inf (усі негативні)")
    ax.set(xlabel="поріг t", ylabel="C(t) = 10·FN + FP", yscale="log", title="Вартість помилок, validation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "cost_validation.png", dpi=150)
    plt.close(fig)


def rule_table(rows: list[tuple[str, dict]]) -> str:
    df = pd.DataFrame(
        {
            "Правило на validation": [n for n, _ in rows],
            "Поріг": [thr(r["threshold"]) for _, r in rows],
            "TP": [r["TP"] for _, r in rows],
            "FP": [r["FP"] for _, r in rows],
            "FN": [r["FN"] for _, r in rows],
            "TN": [r["TN"] for _, r in rows],
            "C": [r["C"] for _, r in rows],
        }
    )
    return md_table(df)


# ---------- пункт 4: тест і помилки ----------
def test_section(saved: dict[str, np.ndarray], t_star: float, out: Path) -> tuple[dict, str, str, str]:
    y, s = saved["test_y"], saved["test_scores"]
    rows, amount = saved["test_row_ids"], saved["test_amount"]
    m = confusion(y, s, t_star)
    m05 = confusion(y, s, STANDARD_T)
    p, r = precision_recall(m["TP"], m["FP"], m["FN"])
    p05, r05 = precision_recall(m05["TP"], m05["FP"], m05["FN"])

    cm = md_table(
        pd.DataFrame(
            {
                "test, t = t*": ["факт 1 (шахрайство)", "факт 0 (легітимна)"],
                "прогноз 1": [m["TP"], m["FP"]],
                "прогноз 0": [m["FN"], m["TN"]],
            }
        )
    )
    metrics = md_table(
        pd.DataFrame(
            {
                "Поріг на test": [f"t* = {thr(t_star)}", "0,5 (для порівняння)"],
                "TP": [m["TP"], m05["TP"]],
                "FP": [m["FP"], m05["FP"]],
                "FN": [m["FN"], m05["FN"]],
                "TN": [m["TN"], m05["TN"]],
                "C": [m["C"], m05["C"]],
                "precision": [num(p), num(p05)],
                "recall": [num(r), num(r05)],
            }
        )
    )

    pred = s >= t_star
    err_type = np.where(pred & (y == 0), "FP", np.where(~pred & (y == 1), "FN", ""))
    errors = pd.DataFrame(
        {
            "row": rows,
            "type": err_type,
            "label": y,
            "score": s.astype(np.float64),
            "amount": amount,
            "distance": np.abs(s.astype(np.float64) - t_star) if np.isfinite(t_star) else np.inf,
        }
    )
    errors = errors[errors["type"] != ""].sort_values("row")
    errors.to_csv(out / "test_errors.csv", index=False)
    first = pd.concat([errors[errors["type"] == "FP"].head(5), errors[errors["type"] == "FN"].head(5)])
    first.to_csv(out / "errors_first5.csv", index=False)
    err_md = md_table(
        pd.DataFrame(
            {
                "Рядок CSV": first["row"],
                "Тип помилки": first["type"],
                "Мітка": first["label"],
                "Оцінка s": [f"{v:.6g}".replace(".", ",") for v in first["score"]],
                "∣s − t*∣": [f"{v:.3g}".replace(".", ",") for v in first["distance"]],
                "Amount": [num(v, 2) for v in first["amount"]],
            }
        )
    )

    # Порівняння по всіх помилках test (контекст до десяти прикладів).
    groups = {
        "FP (усі)": errors[errors["type"] == "FP"],
        "FN (усі)": errors[errors["type"] == "FN"],
    }
    legit, fraud = amount[y == 0], amount[y == 1]
    stat_rows = []
    for name, g in groups.items():
        stat_rows.append(
            [name, len(g), num(g["amount"].median(), 2) if len(g) else "-",
             num(g["amount"].mean(), 2) if len(g) else "-",
             f"{g['score'].median():.3g}".replace(".", ",") if len(g) else "-",
             f"{g['distance'].median():.3g}".replace(".", ",") if len(g) else "-"]
        )
    stat_rows.append(["усі легітимні test", len(legit), num(np.median(legit), 2), num(legit.mean(), 2), "-", "-"])
    stat_rows.append(["усі шахрайські test", len(fraud), num(np.median(fraud), 2), num(fraud.mean(), 2), "-", "-"])
    stats_md = md_table(
        pd.DataFrame(stat_rows, columns=["Група", "n", "медіана Amount", "середнє Amount",
                                         "медіана s", "медіана ∣s − t*∣"])
    )

    info = {
        "t_star": m,
        "t_0.5": m05,
        "precision": p,
        "recall": r,
        "precision_0.5": p05,
        "recall_0.5": r05,
        "n_fp": int((errors["type"] == "FP").sum()),
        "n_fn": int((errors["type"] == "FN").sum()),
        "fp_amount_median": float(groups["FP (усі)"]["amount"].median()) if len(groups["FP (усі)"]) else None,
        "fn_amount_median": float(groups["FN (усі)"]["amount"].median()) if len(groups["FN (усі)"]) else None,
        "fp_distance_median": float(groups["FP (усі)"]["distance"].median()) if len(groups["FP (усі)"]) else None,
        "fn_distance_median": float(groups["FN (усі)"]["distance"].median()) if len(groups["FN (усі)"]) else None,
    }
    return info, cm + "\n\n" + metrics, err_md, stats_md


def fill_readme(path: Path, blocks: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)", re.S)
        if not pattern.search(text):
            print(f"  у README немає блоку AUTO:{name} - пропускаю")
            continue
        text = pattern.sub(lambda mm: f"{mm.group(1)}\n{body}\n{mm.group(3)}", text)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saved", type=Path, default=Path("results"), help="тека зі збереженими прогнозами")
    parser.add_argument("--out", type=Path, default=Path("analysis"), help="тека для результатів аналізу")
    parser.add_argument("--readme", type=Path, default=None, help="README для підстановки таблиць")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    saved = load_predictions(args.saved)
    split_md, split_rows = split_section(saved)
    print(split_md, "\n")

    # ---- пункт 2: validation ----
    y_va, s_va = saved["validation_y"], saved["validation_scores"]
    table = candidate_table(y_va, s_va)
    table.to_csv(out / "thresholds_validation.csv", index=False)  # повна точність, без округлення
    best = select_threshold(table)
    t_star = float(best["threshold"])
    std = confusion(y_va, s_va, STANDARD_T)
    all_neg = row_dict(table, 0)
    assert np.isinf(all_neg["threshold"])
    # Самоперевірка: рядки таблиці для кількох порогів збігаються з прямим підрахунком.
    rng = np.random.default_rng(0)
    for i in [0, len(table) - 1, int(np.argmin(table["C"])), *rng.integers(0, len(table), 50)]:
        row = table.iloc[int(i)]
        direct = confusion(y_va, s_va, row["threshold"])
        assert all(int(row[c]) == direct[c] for c in ("TP", "FP", "FN", "TN", "C")), row
    (out / "threshold.json").write_text(
        json.dumps(
            {
                "t_star": None if np.isinf(t_star) else t_star,
                "t_star_is_inf": bool(np.isinf(t_star)),
                "t_star_hex": float(t_star).hex(),
                "rule": "fraud if score >= t_star; C = 10*FN + FP; ties -> largest threshold",
                "validation": {k: (None if k == "threshold" and np.isinf(v) else v) for k, v in best.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    rules = [("Стандартний поріг", std), ("Мінімум вартості", best), ("Усі негативні", all_neg)]
    rules_md = rule_table(rules)
    curves = plot_curves(y_va, s_va, {"t = 0,5": (std, "s"), "t*": (best, "*")}, out)
    plot_cost(table, t_star, out)
    p_std, r_std = precision_recall(std["TP"], std["FP"], std["FN"])
    p_best, r_best = precision_recall(int(best["TP"]), int(best["FP"]), int(best["FN"]))
    val_md = (
        f"ROC-AUC (validation) = **{num(curves['roc_auc'])}**, "
        f"average precision = {num(curves['average_precision'])}, "
        f"частка шахрайств = {num(curves['base_rate'], 5)}. "
        f"Кандидатів у таблиці: {len(table)} (унікальних оцінок {len(table) - 1} + `+inf`).\n\n"
        f"{rules_md}\n\n"
        f"t* = `{t_star!r}` (у `threshold.json` також точне шістнадцяткове значення `{t_star.hex()}`). "
        f"На validation: precision/recall при 0,5 = {num(p_std)} / {num(r_std)}, "
        f"при t* = {num(p_best)} / {num(r_best)}."
    )
    print(val_md, "\n")

    # ---- пункт 3: перевірки - обов'язково до тесту ----
    ok, check_results = run_checks()
    save_checks(out / "checks", check_results)
    checks_md = checks_markdown(check_results)
    print(checks_md)
    if not ok:
        raise SystemExit("Перевірки пошуку порога не пройдено - тестову оцінку не виконую.")

    # ---- пункт 4: test (поріг уже зафіксовано) ----
    test_info, test_md, err_md, stats_md = test_section(saved, t_star, out)
    print(test_md, "\n\n", err_md, "\n\n", stats_md)

    summary = {
        "split": split_rows,
        "validation": {
            **curves,
            "n_candidates": len(table),
            "t_star": None if np.isinf(t_star) else t_star,
            "standard_0.5": std,
            "min_cost": best,
            "all_negative": {k: (None if k == "threshold" else int(v)) for k, v in all_neg.items()},
        },
        "checks": {k: {"ok": v["ok"], "t": None if np.isinf(v["t_fast"]) else v["t_fast"]}
                   for k, v in check_results.items()},
        "test": test_info,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
        encoding="utf-8",
    )
    blocks = {
        "split": split_md,
        "validation": val_md,
        "checks": checks_md,
        "test": test_md,
        "errors": err_md,
        "error_stats": stats_md,
    }
    (out / "report.md").write_text(
        "\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()) + "\n", encoding="utf-8"
    )
    if args.readme is not None:
        fill_readme(args.readme, blocks)
        print(f"\nТаблиці підставлено в {args.readme}")
    print(f"\nРезультати аналізу: {out.resolve()}")


if __name__ == "__main__":
    main()
