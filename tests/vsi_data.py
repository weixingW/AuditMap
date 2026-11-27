"""Paths to the local VSI data (not in the repository) and skip markers for tests that need it."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "vsi"
RECON_DIR = DATA / "recon"
VIDEO_DIR = DATA / "videos"
SCENE = "arkitscenes/41069025"


def recon_path(video_key: str = SCENE) -> Path:
    return RECON_DIR / f"{video_key.split('/')[-1]}.npz"


def video_path(video_key: str = SCENE) -> Path:
    return VIDEO_DIR / f"{video_key}.mp4"


def needs_scene(video_key: str = SCENE):
    """Skip unless both the reconstruction and the video of `video_key` are on disk."""
    missing = [str(p.relative_to(ROOT)) for p in (recon_path(video_key), video_path(video_key)) if not p.exists()]
    return pytest.mark.skipif(bool(missing), reason="needs the local VSI data: " + ", ".join(missing))


def cached_recons() -> list[str]:
    return sorted(str(p) for p in RECON_DIR.glob("*.npz"))


NO_RECONS = "needs cached reconstructions in data/vsi/recon"
