"""Shared fixtures: default config and one synthetic dataset per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from labelaudit.config import Config, load_config
from labelaudit.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(ROOT / "config" / "default.yaml")


@pytest.fixture(scope="session")
def synth(cfg: Config) -> dict:
    return make_synthetic(seed=cfg.seed, n_cn=300, n_emci=310, mislabel_rate=0.45, cfg=cfg)
