"""Small helpers shared by every stage: config loading, seeding, atomic writes, the run ledger."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML config; a top-level `base:` key names another YAML (relative path) to merge under it."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        merged = load_config(path.parent / base)
        deep_update(merged, cfg)
        cfg = merged
    return expand_paths(cfg)


def deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def expand_paths(cfg: dict) -> dict:
    """Expand ${VAR} and ~ in the `paths` block, so the same config works on the Titan and a laptop."""
    paths = cfg.get("paths", {})
    for k, v in list(paths.items()):
        if isinstance(v, str):
            paths[k] = os.path.expanduser(os.path.expandvars(v))
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def config_hash(obj: Any, n: int = 10) -> str:
    """Stable short hash of a JSON-serialisable object, used to name run folders."""
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def atomic_replace(tmp: Path, final: Path) -> None:
    """Move a finished temporary file into place. Never deletes anything else."""
    os.replace(tmp, final)


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


class Ledger:
    """Append-only CSV of finished units of work, so every stage can be stopped and resumed.

    A row is written only after its outputs are in place; `done(key)` lets a stage skip finished work.
    """

    def __init__(self, path: str | os.PathLike, fields: list[str]):
        self.path = Path(path)
        self.fields = ["key", "status", "time"] + [f for f in fields if f not in ("key", "status", "time")]
        ensure_dir(self.path.parent)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()

    def rows(self) -> list[dict]:
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))

    def done(self, key: str) -> bool:
        return any(r["key"] == key and r["status"] == "done" for r in self.rows())

    def add(self, key: str, status: str = "done", **fields: Any) -> None:
        row = {"key": key, "status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        row.update({k: fields.get(k, "") for k in self.fields if k not in row})
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)
