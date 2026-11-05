"""Utilities: seeding, hardware/software logging, JSON IO."""
from __future__ import annotations

import json
import os
import platform
import random
import sys

import numpy as np
import torch


def load_checkpoint_state(path, device="cpu"):
    """Load a checkpoint and return its state_dict.

    Accepts both the baseline format (``{"state_dict": ...}``) and the
    resumable-training format (``{"model": ...}``).
    """
    ckpt = torch.load(path, map_location=device)
    return ckpt.get("state_dict", ckpt.get("model", ckpt))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _total_ram_gb():
    """Total physical RAM in GB (Windows; returns None elsewhere/on failure)."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return round(stat.ullTotalPhys / (1024 ** 3), 1)
    except Exception:  # noqa: BLE001
        return None


def get_system_info() -> dict:
    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except Exception:  # noqa: BLE001
        torchvision_version = "unknown"

    uname = platform.uname()
    info = {
        "os": f"{uname.system} {uname.release}",
        "machine": uname.machine,
        "python": sys.version.split()[0],
        "cpu": platform.processor() or "unknown",
        "num_cpu_logical": os.cpu_count(),
        "total_ram_gb": _total_ram_gb(),
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": None,
    }
    if torch.cuda.is_available():
        info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def dump_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
