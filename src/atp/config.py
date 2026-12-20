"""Centralised configuration loading and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def canonical_json(obj: Any) -> str:
    """Deterministic JSON serialisation (sorted keys, no whitespace, UTF-8 preserved)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def config_hash(obj: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


class Config(dict):
    """Merged view of all YAML files in configs/ plus environment-variable path overrides."""

    @classmethod
    def load(cls, config_dir: str | Path = CONFIG_DIR, overrides: Mapping | None = None) -> "Config":
        config_dir = Path(config_dir)
        project = load_yaml(config_dir / "project.yaml")
        merged = dict(project)
        merged["lean_envs"] = load_yaml(config_dir / "lean_envs.yaml")
        merged["datasets"] = load_yaml(config_dir / "datasets.yaml")
        if overrides:
            merged = deep_merge(merged, overrides)
        paths = merged.setdefault("paths", {})
        if os.environ.get("ATP_DRIVE_ROOT"):
            paths["drive_root"] = os.environ["ATP_DRIVE_ROOT"]
        if os.environ.get("ATP_LOCAL_ROOT"):
            paths["local_root"] = os.environ["ATP_LOCAL_ROOT"]
        cfg = cls(merged)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        required = [("paths", "drive_root"), ("paths", "local_root"), ("selection", "salt"),
                    ("selection", "pilot"), ("selection", "test"), ("lean_envs", "candidates"),
                    ("datasets", "sources")]
        for a, b in required:
            if a not in self or b not in self[a]:
                raise KeyError(f"Missing required configuration key: {a}.{b}")
        for ds in ("minif2f", "putnambench"):
            for part in ("pilot", "test"):
                n = self["selection"][part].get(ds)
                if not isinstance(n, int) or n < 0:
                    raise ValueError(f"selection.{part}.{ds} must be a non-negative integer, got {n!r}")

    def hash(self, *keys: str) -> str:
        """Hash of the whole config or of selected top-level sections."""
        obj = {k: self[k] for k in keys} if keys else dict(self)
        return config_hash(obj)

    @property
    def drive_root(self) -> Path:
        return Path(self["paths"]["drive_root"])

    @property
    def local_root(self) -> Path:
        return Path(self["paths"]["local_root"])
