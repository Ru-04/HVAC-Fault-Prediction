"""Inputs frozen at Gate G2 (2026-12-20). A failure here means a frozen file was changed."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "data/raw/v2/hvac_raw.csv": "eef6d7fba8c94d90ae7ffeb17e0c7fadaf1681b0d6c57c7e69ee951effa1c1fa",
    "config/generation_config.json": "19a0ff9cd5ae2f0750ba021e9340ca19c544b719116b8315f1fd00d63424fc28",
    "config/generation_config_stress.json": "8c81c93be7234c6bb024d5117a36ac8b241518d990cd57a46f9b01f0231cafd2",     # fixed before any model existed
}


@pytest.mark.parametrize("path", FROZEN)
def test_frozen_file_is_unchanged(path):
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == FROZEN[path]
