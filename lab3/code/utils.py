"""Допоміжні функції: хеші, git, версії, таблиці."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

# Згенеровані результати й README не вважаються «незакоміченими змінами коду».
_GIT_EXCLUDE = [
    ":(exclude)runs", ":(exclude)weights", ":(exclude)checks", ":(exclude)analysis",
    ":(exclude)lab3_model.pt", ":(exclude)README.md",
]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=CODE_DIR, capture_output=True, text=True)

    try:
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"commit": None, "uncommitted_changes": None}
        status = run("status", "--porcelain", "--", ".", *_GIT_EXCLUDE)
        return {"commit": head.stdout.strip(),
                "uncommitted_changes": bool(status.stdout.strip())}
    except FileNotFoundError:
        return {"commit": None, "uncommitted_changes": None}


def versions() -> dict:
    import numpy
    import sklearn
    import torch
    import torchvision
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
        "os": platform.platform(),
    }


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)
