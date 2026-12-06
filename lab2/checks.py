"""Пункт 3. Незалежна перевірка пошуку порога на трьох малих наборах.

Запуск окремо:  uv run python checks.py --out analysis
(analyze.py викликає ці перевірки сам і зупиняється до тестової оцінки, якщо вони не пройшли.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from thresholds import brute_force_select, brute_force_table, candidate_table, select_threshold

SETS: dict[str, tuple[list[float], list[int]]] = {
    # Рівні оцінки 0,7 з різними мітками.
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    # Жодного позитивного прикладу.
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    # 0,8 (мітка 1), одинадцять оцінок 0,5 (перша з міткою 1, решта десять - 0), 0,2 (мітка 0).
    "C": ([0.8] + [0.5] * 11 + [0.2], [1] + [1] + [0] * 10 + [0]),
}

EXPLANATION = {
    "A": "рівні оцінки 0,7 з мітками 1 і 0 мають отримати однаковий прогноз: "
    "кандидат 0,7 один, і обидва об'єкти переходять у «1» одночасно",
    "B": "без позитивів FN = 0 при будь-якому порозі, тож мінімум C = 0 досягається "
    "лише на +inf; перевіряє граничний поріг «усі негативні»",
    "C": "C(0,8) = C(0,5) = 10: перевіряє правило нічиєї - має бути вибрано більший поріг 0,8",
}


def run_checks() -> tuple[bool, dict[str, dict[str, object]]]:
    results: dict[str, dict[str, object]] = {}
    all_ok = True
    for name, (s, y) in SETS.items():
        slow = brute_force_table(y, s)
        slow_t = brute_force_select(slow)
        fast = candidate_table(np.asarray(y), np.asarray(s, dtype=np.float64))
        fast_t = float(select_threshold(fast)["threshold"])
        same_thresholds = np.array_equal(slow["threshold"].to_numpy(), fast["threshold"].to_numpy())
        same_counts = same_thresholds and all(
            np.array_equal(slow[c].to_numpy(), fast[c].to_numpy()) for c in ("TP", "FP", "FN", "TN", "C")
        )
        ok = bool(same_counts and slow_t == fast_t)
        all_ok &= ok
        results[name] = {
            "scores": s,
            "labels": y,
            "slow": slow,
            "fast": fast,
            "t_slow": slow_t,
            "t_fast": fast_t,
            "counts_match": bool(same_counts),
            "threshold_match": slow_t == fast_t,
            "ok": ok,
        }
    return all_ok, results


def fmt_t(t: float) -> str:
    return "+inf" if np.isinf(t) else f"{t:g}".replace(".", ",")


def checks_markdown(results: dict[str, dict[str, object]]) -> str:
    lines = []
    for name, r in results.items():
        slow: pd.DataFrame = r["slow"]  # type: ignore[assignment]
        fast: pd.DataFrame = r["fast"]  # type: ignore[assignment]
        lines.append(f"**Набір {name}** - {EXPLANATION[name]}.\n")
        lines.append("| t | TP | FP | FN | TN | C (перебір) | C (кумсуми) | збіг рядка |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for a, b in zip(slow.itertuples(index=False), fast.itertuples(index=False)):
            same = tuple(a) == tuple(b)
            lines.append(
                f"| {fmt_t(a.threshold)} | {a.TP} | {a.FP} | {a.FN} | {a.TN} "
                f"| {a.C} | {b.C} | {'так' if same else '**ні**'} |"
            )
        lines.append(
            f"\nОбраний поріг: перебір **{fmt_t(r['t_slow'])}**, кумулятивні суми "
            f"**{fmt_t(r['t_fast'])}** - {'збігаються' if r['ok'] else '**НЕ збігаються**'}.\n"
        )
    return "\n".join(lines)


def save_checks(out: Path, results: dict[str, dict[str, object]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, r in results.items():
        slow: pd.DataFrame = r["slow"]  # type: ignore[assignment]
        fast: pd.DataFrame = r["fast"]  # type: ignore[assignment]
        merged = slow.merge(fast, on="threshold", suffixes=("_slow", "_fast"), how="outer")
        merged.sort_values("threshold", ascending=False).to_csv(out / f"check_{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    ok, results = run_checks()
    save_checks(args.out / "checks", results)
    print(checks_markdown(results))
    print("УСІ ПЕРЕВІРКИ ПРОЙДЕНО" if ok else "ПЕРЕВІРКИ НЕ ПРОЙДЕНО")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
