"""ЛР4. FP32 проти INT8: експорт у ONNX, статична квантизація після навчання,
якість із парним порівнянням, дослід із потензорними вагами, затримка на CPU.

Одна команда записує всі числа в lab4_results.json і таблиці в lab4_tables.md:

    uv run python lab4.py --model ../lab3/code/lab3_model.pt \
        --split ../lab3/code/split.csv --data-root <тека з seg_train і seg_test>

Дослід пункту 4 (per_channel=False) виконується лише тоді, коли поруч лежить
PREDICTION_PER_TENSOR.md із прогнозом: без нього команда рахує діапазони каналів,
друкує їх і зупиняється до досліду й до вимірювання затримки.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sklearn
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import transforms

HERE = Path(__file__).resolve().parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Контрольні числа з умови
EXPECTED_SPLIT = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
EXPECTED_CALIB_SUM = 1_921_470
EXPECTED_CALIB_CLASSES = {"buildings": 40, "forest": 35, "glacier": 36,
                          "mountain": 33, "sea": 29, "street": 27}

N_CALIB = 200
EVAL_BATCH = 64
LAT_WARMUP, LAT_RUNS, LAT_ROUNDS = 20, 100, 3

EXPORT_SETTINGS = {"dynamo": False, "opset_version": 17, "input_names": ["input"],
                   "output_names": ["logits"],
                   "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}}}


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- дані

def resolve_dirs(data_root) -> tuple[Path, Path]:
    root = Path(data_root).expanduser()

    def pick(name):
        for cand in (root / name / name, root / name):
            if (cand / CLASSES[0]).is_dir():
                return cand
        raise FileNotFoundError(f"Не знайдено {name}/{name}/<клас> у {root}")

    return pick("seg_train"), pick("seg_test")


def read_split(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name_sum(rows) -> int:
    return sum(int(Path(r["file"]).stem) for r in rows)


def check_split(rows) -> dict:
    out = {}
    for part, (n_exp, s_exp) in EXPECTED_SPLIT.items():
        pr = [r for r in rows if r["part"] == part]
        out[part] = {"count": len(pr), "name_sum": name_sum(pr),
                     "expected_count": n_exp, "expected_name_sum": s_exp,
                     "match": (len(pr), name_sum(pr)) == (n_exp, s_exp)}
    out["all_match"] = all(v["match"] for v in out.values())
    return out


def calibration_rows(rows) -> list[dict]:
    train = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["file"])
    assert len(train) == 1200, len(train)
    idx = np.random.default_rng(0).permutation(len(train))[:N_CALIB]
    return [train[int(i)] for i in idx]


def check_calibration(calib) -> dict:
    by_class = {c: sum(r["label"] == c for r in calib) for c in CLASSES}
    s = name_sum(calib)
    return {"count": len(calib), "name_sum": s, "by_class": by_class,
            "expected_name_sum": EXPECTED_CALIB_SUM, "expected_by_class": EXPECTED_CALIB_CLASSES,
            "match": len(calib) == N_CALIB and s == EXPECTED_CALIB_SUM
                     and by_class == EXPECTED_CALIB_CLASSES}


def eval_transform(img_size):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def load_images(rows, base: Path, tf) -> np.ndarray:
    arr = []
    for r in rows:
        with Image.open(base / r["label"] / r["file"]) as im:
            arr.append(tf(im.convert("RGB")).numpy())
    return np.ascontiguousarray(np.stack(arr).astype(np.float32))


# --------------------------------------------------------------------------- модель

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if list(ck["classes"]) != CLASSES:
        raise ValueError(f"Порядок класів у моделі {ck['classes']} не збігається з {CLASSES}")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = {k: ck[k] for k in ("regime", "seed", "classes", "img_size")}
    meta["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return model, int(ck["img_size"]), meta


def torch_logits(model, x: np.ndarray) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), EVAL_BATCH):
            out.append(model(torch.from_numpy(x[i:i + EVAL_BATCH])).numpy())
    return np.concatenate(out)


def make_session(path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    # рівень оптимізації графа - за замовчуванням
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def ort_logits(sess, x: np.ndarray) -> np.ndarray:
    return np.concatenate([sess.run(["logits"], {"input": x[i:i + EVAL_BATCH]})[0]
                           for i in range(0, len(x), EVAL_BATCH)])


def op_counts(path) -> dict:
    g = onnx.load(str(path)).graph
    counts: dict[str, int] = {}
    for n in g.node:
        counts[n.op_type] = counts.get(n.op_type, 0) + 1
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------- квантизація

class ImageReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному, 1 x 3 x H x W."""

    def __init__(self, x: np.ndarray):
        self.x = x
        self.i = 0

    def get_next(self):
        if self.i >= len(self.x):
            return None
        item = {"input": self.x[self.i:self.i + 1]}
        self.i += 1
        return item

    def rewind(self):
        self.i = 0


def quantize(prep, out, calib_x, per_channel: bool) -> float:
    t0 = time.perf_counter()
    quantize_static(str(prep), str(out), ImageReader(calib_x),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=CalibrationMethod.MinMax)
    return time.perf_counter() - t0


# --------------------------------------------------------------------------- якість

def quality(logits, y, ref_pred=None) -> dict:
    pred = logits.argmax(1)
    d = {"macro_f1": float(f1_score(y, pred, average="macro")),
         "accuracy": float(accuracy_score(y, pred))}
    if ref_pred is not None:
        d["agreement_with_fp32"] = float((pred == ref_pred).mean())
    return d, pred


def paired(pred, ref_pred, y) -> dict:
    n = len(y)
    ok, ok_ref = pred == y, ref_pred == y
    b = int((ok & ~ok_ref).sum())   # варіант правий, FP32 помиляється
    c = int((~ok & ok_ref).sum())   # навпаки
    se = math.sqrt(b + c) / n
    thr = 2 * math.sqrt(b + c)
    differs = abs(b - c) > thr
    if not differs:
        verdict = "не відрізняється від шуму"
    else:
        verdict = "відрізняється від шуму: " + ("INT8 точніша" if b > c else "INT8 гірша")
    p = float(ok_ref.mean())
    se_single = math.sqrt(p * (1 - p) / n)
    return {"b": b, "c": c, "delta_acc": (b - c) / n, "se_delta_acc": se,
            "abs_b_minus_c": abs(b - c), "threshold_2sqrt_b_plus_c": thr,
            "differs_from_noise": bool(differs), "verdict": verdict,
            "se_single_model_fp32": se_single,
            "se_ratio_single_over_paired": se_single / se if se > 0 else None}


# --------------------------------------------------------------------------- діапазони каналів

def channel_ranges(fp32_path) -> dict:
    g = onnx.load(str(fp32_path)).graph
    inits = {i.name: i for i in g.initializer}
    convs = []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[n.input[1]])
        alpha = np.abs(w).reshape(w.shape[0], -1).max(1)
        r = float(alpha.max() / np.median(alpha))
        convs.append({"node": n.name, "weight": n.input[1], "shape": list(w.shape),
                      "alpha_max": float(alpha.max()), "alpha_median": float(np.median(alpha)),
                      "alpha_min": float(alpha.min()), "r": r, "log2_r_bits": math.log2(r)})
    rs = [c["r"] for c in convs]
    med = float(np.median(rs))
    return {"n_conv": len(convs), "convs": convs,
            "top3": sorted(convs, key=lambda c: -c["r"])[:3],
            "median_r": med, "median_r_bits": math.log2(med)}


# --------------------------------------------------------------------------- затримка

def measure_latency(sessions: dict, x1: np.ndarray) -> dict:
    """sessions створені заздалегідь; x1 - підготовлений вхід 1x3xHxW float32."""
    feed = {"input": x1}
    times = {k: [] for k in sessions}
    rounds = {k: [] for k in sessions}
    for _ in range(LAT_ROUNDS):
        for name, sess in sessions.items():          # спершу FP32, потім INT8
            for _ in range(LAT_WARMUP):
                sess.run(None, feed)
            rt = []
            for _ in range(LAT_RUNS):
                t0 = time.perf_counter()
                sess.run(None, feed)
                t1 = time.perf_counter()
                rt.append((t1 - t0) * 1e3)
            times[name].extend(rt)
            rounds[name].append(float(np.percentile(rt, 50)))
    out = {}
    for name in sessions:
        t = np.array(times[name])
        out[name] = {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
                     "mean_ms": float(t.mean()), "p50_by_round_ms": rounds[name],
                     "p50_round_range_ms": [min(rounds[name]), max(rounds[name])],
                     "all_ms": [float(v) for v in t]}
    return out


# --------------------------------------------------------------------------- середовище

def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def cpu_int8_flags() -> list[str] | None:
    """Прапорці INT8-інструкцій (лише Linux, з /proc/cpuinfo)."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                fl = set(line.split(":", 1)[1].split())
                return sorted(f for f in fl if "vnni" in f or f in ("avx2", "avx512bw", "amx_int8"))
    except Exception:
        return None
    return None


def git_info() -> dict:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
        if h.returncode != 0:
            return {"commit": None, "uncommitted_changes": None}
        s = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)*.onnx",
                            ":(exclude)lab4_results.json", ":(exclude)lab4_tables.md",
                            ":(exclude)README.md"], cwd=HERE, capture_output=True, text=True)
        return {"commit": h.stdout.strip(), "uncommitted_changes": bool(s.stdout.strip())}
    except FileNotFoundError:
        return {"commit": None, "uncommitted_changes": None}


def environment() -> dict:
    return {"cpu": cpu_name(), "cpu_int8_flags_linux": cpu_int8_flags(),
            "machine": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "onnx": onnx.__version__,
            "onnxruntime": ort.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "ort_providers": ["CPUExecutionProvider"],
            "intra_op_num_threads": 1, "inter_op_num_threads": 1,
            "graph_optimization_level": "default (ORT_ENABLE_ALL)",
            "latency_batch_size": 1, "torch_num_threads_for_reference": torch.get_num_threads(),
            "git": git_info()}


# --------------------------------------------------------------------------- таблиці

def n2(v):
    return f"{v:.2f}".replace(".", ",")


def f4(v):
    return f"{v:.4f}".replace(".", ",")


def tables_md(R) -> str:
    L = []
    s, cal = R["split_check"], R["calibration"]
    L += ["## Контроль поділу й калібрувальної вибірки", "",
          "| Частина | Кількість | Сума імен | Збіг |", "|---|---|---|---|"]
    for p in ("train", "test"):
        L.append(f"| {p} | {s[p]['count']} | {s[p]['name_sum']:,} | {'так' if s[p]['match'] else 'НІ'} |".replace(",", " "))
    L += ["", f"Калібрувальна вибірка: {cal['count']} зображень, сума імен " + f"{cal['name_sum']:,}; ".replace(",", " ")
          + ", ".join(f"{k} {v}" for k, v in cal["by_class"].items())
          + f". Збіг з контролем: {'так' if cal['match'] else 'НІ'}.", ""]
    e = R["export_check"]
    L += ["## 1. Експорт", "", "| Величина | Значення |", "|---|---|",
          f"| max abs різниця логітів ONNX − PyTorch | {e['max_abs_logit_diff']:.2e} |",
          f"| Збіг класів (argmax) | {f4(e['class_agreement'])} |",
          f"| macro-F1 PyTorch | {f4(e['macro_f1_torch'])} |",
          f"| macro-F1 ONNX FP32 | {f4(e['macro_f1_onnx'])} |",
          f"| Вузлів Conv / BatchNormalization | {e['n_conv']} / {e['n_batchnorm']} |", ""]
    t = R["timings_s"]
    L += ["Час: " + "; ".join(f"{k} {n2(v)} с" for k, v in t.items()), ""]
    L += ["## 3. Якість (test, n = 1502)", "",
          "| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE | Вердикт |",
          "|---|---|---|---|---|---|---|---|"]
    q = R["quality"]
    L.append(f"| FP32 | {f4(q['fp32']['macro_f1'])} | {f4(q['fp32']['accuracy'])} | 1 | 0 | 0 | – | – |")
    for k, lab in (("int8", "INT8 (per-channel)"), ("int8_per_tensor", "INT8 per-tensor (дослід)")):
        if k in q:
            v, p = q[k], R["paired"][k]
            L.append(f"| {lab} | {f4(v['macro_f1'])} | {f4(v['accuracy'])} | {f4(v['agreement_with_fp32'])} | "
                     f"{p['b']} | {p['c']} | {p['delta_acc']:+.4f} ± {p['se_delta_acc']:.4f} | {p['verdict']} |".replace(".", ","))
    p = R["paired"]["int8"]
    L += ["", f"SE однієї моделі √(p(1−p)/n) = {f4(p['se_single_model_fp32'])}; парна SE = {f4(p['se_delta_acc'])}; "
          f"відношення {n2(p['se_ratio_single_over_paired'])}.", ""]
    cr = R["channel_ranges"]
    L += ["## 4. Діапазони каналів", "", "| Згортка | Форма | r = max αc / median αc | log2 r, біт |", "|---|---|---|---|"]
    for c in cr["top3"]:
        L.append(f"| `{c['node']}` | {'×'.join(map(str, c['shape']))} | {n2(c['r'])} | {n2(c['log2_r_bits'])} |")
    L += ["", f"Медіана r за {cr['n_conv']} згортками: {n2(cr['median_r'])} ({n2(cr['median_r_bits'])} біта).", "",
          "<details><summary>Усі згортки</summary>", "", "| Згортка | r | log2 r |", "|---|---|---|"]
    for c in cr["convs"]:
        L.append(f"| `{c['node']}` | {n2(c['r'])} | {n2(c['log2_r_bits'])} |")
    L += ["", "</details>", ""]
    if "latency" in R:
        lat, sz = R["latency"], R["file_size_mb"]
        L += ["## 5. Затримка (B = 1, 1 потік, 3 × (20 прогрівів + 100 вимірів))", "",
              "| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |", "|---|---|---|---|---|"]
        for k, lab in (("fp32", "FP32"), ("int8", "INT8")):
            v = lat[k]
            L.append(f"| {lab} | {sz[k]:.2f} | {v['p50_ms']:.2f} | {v['p95_ms']:.2f} | "
                     + " / ".join(f"{x:.2f}" for x in v["p50_by_round_ms"]) + " |")
        L[-2:] = [l.replace(".", ",") for l in L[-2:]]
        s = R["speedup"]
        rf, ri = lat["fp32"]["p50_round_range_ms"], lat["int8"]["p50_round_range_ms"]
        L += ["", f"Розмір менший у {n2(s['size_ratio'])} раза; прискорення p50 ×{n2(s['p50'])}, p95 ×{n2(s['p95'])}. "
              f"Відрізки p50 за раундами: FP32 [{n2(rf[0])}; {n2(rf[1])}], INT8 [{n2(ri[0])}; {n2(ri[1])}] — "
              + ("не перетинаються: зміна затримки виміряна." if s["measured"] else "перетинаються: зміна не виміряна.")]
        L += [""]
    env = R["environment"]
    L += ["## Середовище", "", f"CPU: {env['cpu']}; ОС: {env['os']}; Python {env['python']}, PyTorch {env['torch']}, "
          f"torchvision {env['torchvision']}, ONNX {env['onnx']}, ONNX Runtime {env['onnxruntime']}; "
          f"intra/inter потоків 1/1; пакет 1.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- головна

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="lab3_model.pt")
    ap.add_argument("--split", required=True, help="split.csv з ЛР3")
    ap.add_argument("--data-root", required=True, help="тека з seg_train і seg_test")
    ap.add_argument("--out-dir", default=str(HERE), help="куди писати .onnx, json і md")
    ap.add_argument("--prediction", default=str(HERE / "PREDICTION_PER_TENSOR.md"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp32, prep = out / "lab4_fp32.onnx", out / "lab4_fp32_prep.onnx"
    int8, int8_pt = out / "lab4_int8.onnx", out / "lab4_int8_per_tensor.onnx"
    R: dict = {"environment": environment(), "settings": {
        "export": EXPORT_SETTINGS,
        "quant_pre_process": {"skip_symbolic_shape": True},
        "quantize_static": {"quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
                            "per_channel": True, "calibrate_method": "MinMax", "other": "defaults"},
        "session": {"providers": ["CPUExecutionProvider"], "intra_op_num_threads": 1,
                    "inter_op_num_threads": 1, "graph_optimization_level": "default"},
        "quality": {"part": "test", "n": 1502, "batch": EVAL_BATCH},
        "latency": {"batch": 1, "threads": 1, "rounds": LAT_ROUNDS, "warmup": LAT_WARMUP, "runs": LAT_RUNS},
        "transform": {"resize": "img_size x img_size", "mean": MEAN, "std": STD}}}
    log("Середовище:", {k: v for k, v in R["environment"].items() if k != "git"})

    # --- поділ і калібрувальна вибірка
    rows = read_split(args.split)
    R["split_sha256"] = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    R["split_check"] = check_split(rows)
    log("Контроль поділу:", R["split_check"])
    if not R["split_check"]["all_match"]:
        sys.exit("Поділ не збігається з контрольним рядком «Разом» ЛР3: виправте ЛР3.")
    calib = calibration_rows(rows)
    R["calibration"] = check_calibration(calib)
    R["calibration"]["files"] = [r["file"] for r in calib]
    log("Калібрувальна вибірка:", {k: v for k, v in R["calibration"].items() if k != "files"})
    if not R["calibration"]["match"]:
        sys.exit("Калібрувальна вибірка не збігається з контролем.")

    # --- модель і дані
    model, img_size, meta = load_model(args.model)
    R["model"] = meta
    tf = eval_transform(img_size)
    train_dir, test_dir = resolve_dirs(args.data_root)
    test_rows = [r for r in rows if r["part"] == "test"]
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    t0 = time.perf_counter()
    x_test = load_images(test_rows, test_dir, tf)
    x_calib = load_images(calib, train_dir, tf)
    log(f"Завантажено test {x_test.shape} і калібрування {x_calib.shape} за {time.perf_counter() - t0:.1f} с")

    # --- 1. Експорт і перевірка
    timings = {}
    t0 = time.perf_counter()
    torch.onnx.export(model, torch.from_numpy(x_test[:1]), str(fp32), **EXPORT_SETTINGS)
    timings["export"] = time.perf_counter() - t0
    onnx.checker.check_model(str(fp32))
    z_t = torch_logits(model, x_test)
    sess_fp32 = make_session(fp32)
    z_o = ort_logits(sess_fp32, x_test)
    ops = op_counts(fp32)
    q_t, pred_t = quality(z_t, y)
    q_fp32, pred_fp32 = quality(z_o, y)
    R["export_check"] = {"max_abs_logit_diff": float(np.abs(z_o - z_t).max()),
                         "class_agreement": float((pred_t == pred_fp32).mean()),
                         "macro_f1_torch": q_t["macro_f1"], "macro_f1_onnx": q_fp32["macro_f1"],
                         "accuracy_torch": q_t["accuracy"], "accuracy_onnx": q_fp32["accuracy"],
                         "n_conv": ops.get("Conv", 0), "n_batchnorm": ops.get("BatchNormalization", 0),
                         "op_counts": ops}
    log("Експорт:", {k: v for k, v in R["export_check"].items() if k != "op_counts"})
    if R["export_check"]["max_abs_logit_diff"] >= 1e-3 or R["export_check"]["class_agreement"] < 1:
        log("УВАГА: експорт не пройшов контроль (різниця ≥ 1e-3 або класи не збігаються)")

    # --- 2. Квантизація
    t0 = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    timings["quant_pre_process"] = time.perf_counter() - t0
    timings["quantize_static_per_channel"] = quantize(prep, int8, x_calib, per_channel=True)
    R["int8_op_counts"] = op_counts(int8)
    log("Квантизовано:", timings)

    # --- 3. Якість
    sess_int8 = make_session(int8)
    q_int8, pred_int8 = quality(ort_logits(sess_int8, x_test), y, pred_fp32)
    q_fp32["agreement_with_fp32"] = 1.0
    R["quality"] = {"fp32": q_fp32, "int8": q_int8}
    R["paired"] = {"int8": paired(pred_int8, pred_fp32, y)}
    log("Якість:", R["quality"], R["paired"])

    # --- 4. Діапазони каналів
    R["channel_ranges"] = channel_ranges(fp32)
    cr = R["channel_ranges"]
    log("Діапазони каналів, топ-3:", [(c["node"], round(c["r"], 2)) for c in cr["top3"]],
        "медіана r", round(cr["median_r"], 2), f"({cr['median_r_bits']:.2f} біта)")
    R["timings_s"] = timings

    pred_path = Path(args.prediction)
    if not pred_path.exists() or not pred_path.read_text(encoding="utf-8").strip():
        (out / "lab4_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "lab4_tables.md").write_text(tables_md(R), encoding="utf-8")
        sys.exit(f"\nЗапишіть прогноз досліду з потензорними вагами у {pred_path} "
                 "(за числами вище), закомітьте його й запустіть команду знову. "
                 "Дослід і вимірювання затримки ще не виконувались.")
    R["prediction_per_tensor"] = {"file": pred_path.name,
                                  "sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
                                  "text": pred_path.read_text(encoding="utf-8")}

    timings["quantize_static_per_tensor"] = quantize(prep, int8_pt, x_calib, per_channel=False)
    sess_pt = make_session(int8_pt)
    q_pt, pred_pt = quality(ort_logits(sess_pt, x_test), y, pred_fp32)
    R["quality"]["int8_per_tensor"] = q_pt
    R["paired"]["int8_per_tensor"] = paired(pred_pt, pred_fp32, y)
    R["per_tensor_vs_per_channel_agreement"] = float((pred_pt == pred_int8).mean())
    log("Потензорні ваги:", q_pt, R["paired"]["int8_per_tensor"])
    del sess_pt

    # --- 5. Затримка: сесії вже створені, вхід підготовлено заздалегідь
    x1 = np.ascontiguousarray(x_test[:1])
    R["latency_input"] = {"file": test_rows[0]["file"], "shape": list(x1.shape), "dtype": str(x1.dtype)}
    del x_test, x_calib
    R["latency"] = measure_latency({"fp32": sess_fp32, "int8": sess_int8}, x1)
    R["file_size_mb"] = {"fp32": fp32.stat().st_size / 1e6, "int8": int8.stat().st_size / 1e6,
                         "int8_per_tensor": int8_pt.stat().st_size / 1e6}
    R["file_size_bytes"] = {"fp32": fp32.stat().st_size, "int8": int8.stat().st_size,
                            "int8_per_tensor": int8_pt.stat().st_size}
    lf, li = R["latency"]["fp32"], R["latency"]["int8"]
    R["speedup"] = {"p50": lf["p50_ms"] / li["p50_ms"], "p95": lf["p95_ms"] / li["p95_ms"],
                    "size_ratio": R["file_size_mb"]["fp32"] / R["file_size_mb"]["int8"],
                    "measured": bool(lf["p50_round_range_ms"][0] > li["p50_round_range_ms"][1]
                                     or li["p50_round_range_ms"][0] > lf["p50_round_range_ms"][1])}
    log("Затримка:", {k: {kk: vv for kk, vv in v.items() if kk != "all_ms"} for k, v in R["latency"].items()})
    log("Розмір, МБ:", R["file_size_mb"], "Прискорення:", R["speedup"])

    (out / "lab4_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "lab4_tables.md").write_text(tables_md(R), encoding="utf-8")
    log(f"\nЗаписано {out / 'lab4_results.json'} і {out / 'lab4_tables.md'}")


if __name__ == "__main__":
    main()
