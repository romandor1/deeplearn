"""Підрахунок матриці плутанини, вартості помилок і пошук порога.

Правило рішення: шахрайство (клас 1), якщо s >= t.
Вартість: C(t) = 10 * FN(t) + FP(t).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

COST_FN = 10
COST_FP = 1
COLUMNS = ["threshold", "TP", "FP", "FN", "TN", "C"]


def cost(fn: int, fp: int) -> int:
    return COST_FN * fn + COST_FP * fp


def confusion(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, int]:
    """TP, FP, FN, TN і C для одного порога за правилом s >= t (векторно, O(n))."""
    y = np.asarray(y)
    pred = np.asarray(s) >= t
    pos = y == 1
    tp = int(np.count_nonzero(pred & pos))
    fp = int(np.count_nonzero(pred & ~pos))
    fn = int(np.count_nonzero(~pred & pos))
    tn = int(np.count_nonzero(~pred & ~pos))
    return {"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost(fn, fp)}


def candidate_table(y: np.ndarray, s: np.ndarray) -> pd.DataFrame:
    """Повна таблиця кандидатів через сортування й кумулятивні суми, O(n log n).

    Кандидати: +inf і всі унікальні оцінки. Рядки впорядковані за спаданням порога:
    перший рядок +inf («усі негативні»), останній - найменша оцінка («усі позитивні»).

    Для унікального значення u_k (за спаданням) прогноз «1» отримують усі об'єкти з
    s >= u_k, тобто всі групи рівних оцінок від найбільшої до u_k включно. Тому
    TP(u_k) - кумулятивна сума кількостей позитивів у групах 1..k, FP(u_k) - те саме
    для негативів. Рівні оцінки потрапляють в одну групу й отримують однаковий прогноз.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y і s мають бути одновимірними масивами однакової довжини")
    if np.isnan(s).any():
        raise ValueError("Оцінки містять NaN")
    pos_total = int(np.count_nonzero(y == 1))
    neg_total = len(y) - pos_total

    # np.unique сортує (O(n log n)); inverse - номер групи кожного об'єкта.
    uniq, inverse = np.unique(s, return_inverse=True)
    pos_per = np.bincount(inverse, weights=(y == 1), minlength=len(uniq)).astype(np.int64)
    neg_per = np.bincount(inverse, weights=(y != 1), minlength=len(uniq)).astype(np.int64)
    # Розвертаємо: від найбільшої оцінки до найменшої.
    uniq, pos_per, neg_per = uniq[::-1], pos_per[::-1], neg_per[::-1]

    tp = np.concatenate([[0], np.cumsum(pos_per)])
    fp = np.concatenate([[0], np.cumsum(neg_per)])
    fn = pos_total - tp
    tn = neg_total - fp
    thresholds = np.concatenate([[np.inf], uniq.astype(np.float64)])
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "C": COST_FN * fn + COST_FP * fp,
        }
    )


def row_dict(table: pd.DataFrame, i: int) -> dict[str, float | int]:
    """Рядок таблиці як словник із цілими лічильниками й дійсним порогом."""
    row = table.iloc[i]
    return {"threshold": float(row["threshold"]), **{c: int(row[c]) for c in COLUMNS[1:]}}


def select_threshold(table: pd.DataFrame) -> dict[str, float | int]:
    """Рядок із мінімальною вартістю; за нічиєї - найбільший поріг.

    Таблиця впорядкована за спаданням порога, тому перший мінімум (argmin)
    і є найбільшим порогом серед мінімумів.
    """
    thr = table["threshold"].to_numpy()
    if not np.all(thr[:-1] > thr[1:]):
        raise ValueError("Таблиця має бути строго спадною за порогом")
    return row_dict(table, int(np.argmin(table["C"].to_numpy())))


def brute_force_table(y: list[int], s: list[float]) -> pd.DataFrame:
    """Незалежний повільний перебір: для кожного кандидата пряме застосування s_i >= t.

    Не використовує candidate_table / confusion: свій список кандидатів, свій підрахунок,
    свій вибір порога. O(n * кількість кандидатів), лише для малих наборів.
    """
    candidates = [math.inf] + sorted(set(float(v) for v in s), reverse=True)
    rows = []
    for t in candidates:
        tp = fp = fn = tn = 0
        for si, yi in zip(s, y):
            predicted_fraud = si >= t
            if predicted_fraud and yi == 1:
                tp += 1
            elif predicted_fraud and yi == 0:
                fp += 1
            elif not predicted_fraud and yi == 1:
                fn += 1
            else:
                tn += 1
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": 10 * fn + fp})
    return pd.DataFrame(rows, columns=COLUMNS)


def brute_force_select(table: pd.DataFrame) -> float:
    """Вибір порога перебором: мінімальна вартість, серед рівних - максимальний поріг."""
    best_t, best_c = None, None
    for t, c in zip(table["threshold"], table["C"]):
        if best_c is None or c < best_c or (c == best_c and t > best_t):
            best_t, best_c = t, c
    return float(best_t)


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None]:
    """None, якщо знаменник нульовий (метрика не визначена)."""
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    return precision, recall
