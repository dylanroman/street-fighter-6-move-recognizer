"""Pipeline configuration: YAML files plus dotted ``key.subkey=value`` overrides.

Every stage notebook loads its config in its parameters cell, e.g.::

    cfg = load_config(resolve_path("configs/default.yaml"), ["device=mps"])
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _parse_value(raw: str) -> Any:
    """Parse an override value with YAML rules (ints, floats, bools, lists, null)."""
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Return a copy of ``cfg`` with ``a.b.c=value`` overrides applied."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        node = cfg
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = _parse_value(raw)
    return cfg


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    return apply_overrides(cfg, overrides)


def resolve_path(p: str | Path) -> Path:
    """Resolve config paths relative to the repo root (absolute paths pass through)."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


DEVICES = ("auto", "cpu", "mps", "cuda")


def resolve_device(name: str = "auto") -> str:
    """The torch device for the config's ``device``. ``auto`` picks an NVIDIA GPU (CUDA, on
    Linux or Windows/WSL2) if there is one, else the Apple GPU (MPS), else the CPU.
    Explicit names (``cpu``, ``mps``, ``cuda``, ``cuda:1``) are returned unchanged."""
    name = str(name or "auto").strip().lower()
    if name.split(":")[0] not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES} (or cuda:N), got {name!r}")
    if name != "auto":
        return name
    import torch  # only needed for auto

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
