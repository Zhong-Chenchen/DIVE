#!/usr/bin/env python3
"""Print a read-only report of the environment used for a DIVE run.

The script deliberately has no package-install or model-loading side effects and
works when optional dependencies (including torch) are unavailable.
"""

from __future__ import annotations

import importlib
import platform
import subprocess
import sys
from pathlib import Path


PACKAGES = ("torch", "transformers", "numpy", "pytest")


def _version(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - depends on the host
        return f"unavailable ({type(exc).__name__})"
    return str(getattr(module, "__version__", "unknown"))


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    for package in PACKAGES:
        print(f"{package}: {_version(package)}")

    try:
        import torch
    except Exception:
        print("cuda_available: unavailable (torch not installed)")
        print("gpu: unavailable (torch not installed)")
    else:
        available = bool(torch.cuda.is_available())
        print(f"cuda_available: {available}")
        if available:
            print(f"gpu: {torch.cuda.get_device_name(0)}")
        else:
            print("gpu: none")

    print(f"git_commit: {_git_commit()}")


if __name__ == "__main__":
    main()
