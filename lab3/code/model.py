"""Модель, режими навчання, оптимізатор, set_train_mode, оцінювання."""
from __future__ import annotations

import platform

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
import torchvision
from torchvision.models import ResNet18_Weights

from data import CLASSES

REGIMES = ("scratch", "frozen", "unfreeze")

# Що навчається (верхні модулі); None = усе
TRAINABLE = {"scratch": None, "frozen": ("fc",), "unfreeze": ("layer4", "fc")}

# Модулі, які під час навчання переводяться в eval()
EVAL_MODULES = {
    "scratch": (),
    "frozen": ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"),
    "unfreeze": ("conv1", "bn1", "layer1", "layer2", "layer3"),
}

LR_HEAD = 3e-3
LR_BACKBONE = 3e-4
WEIGHT_DECAY = 1e-4

TOP_MODULES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc")


def build_model(regime: str, seed: int, weights_file: str | None = None) -> nn.Module:
    """Кроки 1-4 з умови (крок 5 - перенесення на пристрій і оптимізатор - робить викликач).

    weights_file: необов'язковий локальний файл ваг ImageNet (state_dict). Якщо його
    не вказано, ваги завантажує torchvision. Споживання генератора випадкових чисел
    в обох варіантах однакове.
    """
    assert regime in REGIMES
    torch.manual_seed(seed)
    np.random.seed(seed)

    if regime == "scratch":
        model = torchvision.models.resnet18(weights=None)
    elif weights_file:
        model = torchvision.models.resnet18(weights=None)
        sd = torch.load(weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        model = torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    model.fc = nn.Linear(512, len(CLASSES))

    trainable = TRAINABLE[regime]
    for name, p in model.named_parameters():
        p.requires_grad = True if trainable is None else name.split(".")[0] in trainable
    return model


def make_optimizer(model: nn.Module, regime: str) -> torch.optim.AdamW:
    """AdamW з weight_decay=1e-4 у всіх групах; параметри без градієнта не передаються."""
    if regime == "scratch":
        groups = [{"name": "all", "params": list(model.parameters()), "lr": LR_HEAD}]
    elif regime == "frozen":
        groups = [{"name": "fc", "params": list(model.fc.parameters()), "lr": LR_HEAD}]
    else:
        groups = [
            {"name": "fc", "params": list(model.fc.parameters()), "lr": LR_HEAD},
            {"name": "layer4", "params": list(model.layer4.parameters()), "lr": LR_BACKBONE},
        ]
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def set_train_mode(model: nn.Module, regime: str) -> None:
    """model.train(), потім eval() для кожного модуля зі стовпця «У eval()» (BN у них теж)."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


# --------------------------------------------------------------------------- пристрій

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if device.type == "mps":
        return f"mps ({platform.processor() or platform.machine()})"
    return f"cpu ({platform.processor() or platform.machine()})"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# --------------------------------------------------------------------------- оцінювання

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device):
    """Логіти (N, 6) float32 у порядку завантажувача і мітки."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def macro_f1(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(1), average="macro",
                          labels=list(range(len(CLASSES))), zero_division=0))
