"""Shared test fixtures."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_recon(tmp_path):
    """make(*video_keys) -> a recon_root with an empty `<leaf>.npz` per video (the harness only checks existence)."""
    def make(*video_keys: str) -> str:
        d = tmp_path / "recon"
        d.mkdir(exist_ok=True)
        for vk in video_keys or ("arkitscenes/41069025",):
            (d / f"{vk.split('/')[-1]}.npz").write_bytes(b"")
        return str(d)
    return make
