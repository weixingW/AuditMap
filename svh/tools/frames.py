"""Frame access (replay, frame, zoom): pure local image transforms, no model behind them.

Agents never receive a path to the raw video file.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TOOL_VERSION = "frames_v1"


@dataclass(frozen=True)
class VideoInfo:
    video_key: str
    path: str
    n_frames: int
    fps: float
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0

    def to_dict(self) -> dict:
        return {
            "video_key": self.video_key, "n_frames": self.n_frames,
            "fps": round(self.fps, 3), "width": self.width, "height": self.height,
            "duration_seconds": round(self.duration, 2),
        }


class FrameStore:
    """Decodes and caches frames for one video root."""

    def __init__(self, video_root: str | Path, cache_dir: str | Path | None = None,
                 max_long_edge: int = 640, jpeg_quality: int = 90,
                 image_format: str = "jpeg") -> None:
        self.video_root = Path(video_root)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_long_edge = max_long_edge
        self.jpeg_quality = jpeg_quality
        self.image_format = image_format
        self._info: dict[str, VideoInfo] = {}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, video_key: str) -> Path:
        return self.video_root / f"{video_key}.mp4"

    def info(self, video_key: str) -> VideoInfo:
        if video_key in self._info:
            return self._info[video_key]
        p = self.path_for(video_key)
        if not p.exists():
            raise FileNotFoundError(f"no video for {video_key!r} at {p}")
        cap = cv2.VideoCapture(str(p))
        try:
            vi = VideoInfo(
                video_key=video_key, path=str(p),
                n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        finally:
            cap.release()
        self._info[video_key] = vi
        return vi

    def _cache_key(self, video_key: str, op: str, args: dict) -> str:
        blob = json.dumps({"v": video_key, "op": op, "a": args,
                           "tv": TOOL_VERSION, "mle": self.max_long_edge,
                           "fmt": self.image_format},
                          sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / f"{key}.{self.image_format}"

    def _read_frames(self, video_key: str, indices: list[int]) -> list[np.ndarray]:
        """Decode the requested indices; multi-frame requests sweep forward once (seeking is unreliable on some codecs)."""
        p = self.path_for(video_key)
        want = sorted(set(indices))
        out: dict[int, np.ndarray] = {}
        cap = cv2.VideoCapture(str(p))
        try:
            if len(want) == 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
                ok, fr = cap.read()
                if ok:
                    out[want[0]] = fr
            else:
                target = set(want)
                idx = 0
                last = max(want)
                while idx <= last:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    if idx in target:
                        out[idx] = fr
                    idx += 1
        finally:
            cap.release()
        return [out[i] for i in want if i in out]

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if self.max_long_edge <= 0 or long_edge <= self.max_long_edge:
            return img
        scale = self.max_long_edge / long_edge
        return cv2.resize(img, (max(1, int(round(w * scale))),
                                max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA)

    def _encode(self, img: np.ndarray) -> bytes:
        if self.image_format == "jpeg":
            ok, buf = cv2.imencode(".jpg", img,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        else:
            ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("frame encode failed")
        return buf.tobytes()

    def replay(self, video_key: str, n: int = 32) -> list[dict]:
        """n frames evenly spaced over the whole video."""
        vi = self.info(video_key)
        if vi.n_frames <= 0:
            raise RuntimeError(f"{video_key}: no frames")
        n = max(1, min(n, vi.n_frames))
        idxs = [int(round(i * (vi.n_frames - 1) / max(1, n - 1))) for i in range(n)]
        frames = self._read_frames(video_key, idxs)
        out = []
        for i, fr in zip(sorted(set(idxs)), frames):
            img = self._resize(fr)
            out.append({
                "frame_index": i,
                "timestamp": round(i / vi.fps, 2) if vi.fps else None,
                "width": img.shape[1], "height": img.shape[0],
                "bytes": self._encode(img),
            })
        return out

    def replay_range(self, video_key: str, n: int = 16,
                     start_time: float = 0.0,
                     end_time: float | None = None) -> list[dict]:
        """n frames evenly spaced over [start_time, end_time]."""
        vi = self.info(video_key)
        if vi.n_frames <= 0:
            raise RuntimeError(f"{video_key}: no frames")
        dur = vi.duration or 0.0
        end_time = dur if end_time is None else end_time
        start_time = max(0.0, min(start_time, dur))
        end_time = max(0.0, min(end_time, dur))
        if end_time < start_time:
            start_time, end_time = end_time, start_time
        i0 = int(round(start_time * vi.fps)) if vi.fps else 0
        i1 = int(round(end_time * vi.fps)) if vi.fps else vi.n_frames - 1
        i0 = max(0, min(i0, vi.n_frames - 1))
        i1 = max(i0, min(i1, vi.n_frames - 1))

        n = max(1, min(n, (i1 - i0) + 1))
        if n == 1:
            idxs = [i0]
        else:
            idxs = [int(round(i0 + k * (i1 - i0) / (n - 1))) for k in range(n)]
        frames = self._read_frames(video_key, idxs)
        out = []
        for i, fr in zip(sorted(set(idxs)), frames):
            img = self._resize(fr)
            out.append({
                "frame_index": i,
                "timestamp": round(i / vi.fps, 2) if vi.fps else 0.0,
                "width": img.shape[1], "height": img.shape[0],
                "bytes": self._encode(img),
            })
        return out

    def _read_one(self, video_key: str, index: int):
        """One decoded frame; retries because a read can come back empty under load on a good file."""
        for attempt in range(3):
            frames = self._read_frames(video_key, [index])
            if frames:
                return frames[0]
            time.sleep(0.25 * (attempt + 1))
        return None

    def frame(self, video_key: str, index: int | None = None,
              timestamp: float | None = None) -> dict:
        """One frame, addressed by index or timestamp."""
        vi = self.info(video_key)
        if index is None and timestamp is None:
            raise ValueError("provide index or timestamp")
        if index is None:
            index = int(round(timestamp * vi.fps)) if vi.fps else 0
        index = max(0, min(int(index), vi.n_frames - 1))
        fr = self._read_one(video_key, index)
        if fr is None:
            raise RuntimeError(f"{video_key}: could not decode frame {index} after 3 attempts")
        frames = [fr]
        img = self._resize(frames[0])
        return {
            "frame_index": index,
            "timestamp": round(index / vi.fps, 2) if vi.fps else None,
            "width": img.shape[1], "height": img.shape[0],
            "bytes": self._encode(img),
        }

    def zoom(self, video_key: str, index: int | None = None,
             timestamp: float | None = None,
             box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
             upscale: int = 2) -> dict:
        """A magnified crop of one frame; `box` is (x0, y0, x1, y1) in normalised [0, 1] coordinates."""
        vi = self.info(video_key)
        if index is None and timestamp is None:
            raise ValueError("provide index or timestamp")
        if index is None:
            index = int(round(timestamp * vi.fps)) if vi.fps else 0
        index = max(0, min(int(index), vi.n_frames - 1))
        fr = self._read_one(video_key, index)
        if fr is None:
            raise RuntimeError(f"{video_key}: could not decode frame {index} after 3 attempts")
        frames = [fr]
        raw = frames[0]
        h, w = raw.shape[:2]
        x0, y0, x1, y1 = box
        x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
        y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
        px0, px1 = int(x0 * w), max(int(x1 * w), int(x0 * w) + 1)
        py0, py1 = int(y0 * h), max(int(y1 * h), int(y0 * h) + 1)
        crop = raw[py0:py1, px0:px1]
        if upscale and upscale > 1:
            crop = cv2.resize(crop, (crop.shape[1] * upscale, crop.shape[0] * upscale),
                              interpolation=cv2.INTER_CUBIC)
        img = self._resize(crop)
        return {
            "frame_index": index,
            "timestamp": round(index / vi.fps, 2) if vi.fps else None,
            "box": [round(v, 4) for v in (x0, y0, x1, y1)],
            "width": img.shape[1], "height": img.shape[0],
            "bytes": self._encode(img),
        }


def to_b64(frame: dict) -> str:
    return base64.b64encode(frame["bytes"]).decode()
