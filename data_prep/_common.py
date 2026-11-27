"""Helpers shared by the data-preparation scripts.

A manifest is a JSON object whose ``items`` hold exactly the keys in ``ITEM_KEYS`` (``svh.bench.vsi.Item``);
other top-level keys are provenance only.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

ITEM_KEYS = ("id", "dataset", "scene_name", "question_type", "question", "ground_truth", "options")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def items_digest(items) -> str:
    """Order-sensitive digest of a manifest's items, independent of the file's formatting."""
    blob = json.dumps(list(items), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(blob.encode())


def video_key(item: dict) -> str:
    return f"{item['dataset']}/{item['scene_name']}"


def sorted_video_keys(items) -> list[str]:
    return sorted({video_key(it) for it in items})


def validate_items(items) -> None:
    """Fail loudly on anything ``svh.bench.vsi.Item(**item)`` would reject or silently mangle."""
    seen: set[int] = set()
    for it in items:
        if tuple(it) != ITEM_KEYS:
            raise ValueError(f"item {it.get('id')!r}: keys {tuple(it)} != {ITEM_KEYS}")
        if not isinstance(it["id"], int) or isinstance(it["id"], bool):
            raise ValueError(f"item id must be an int, got {it['id']!r}")
        if it["id"] in seen:
            raise ValueError(f"duplicate item id {it['id']}")
        seen.add(it["id"])
        for k in ("dataset", "scene_name", "question_type", "question", "ground_truth"):
            if not isinstance(it[k], str) or not it[k]:
                raise ValueError(f"item {it['id']}: {k} must be a non-empty string")
        opts = it["options"]
        if opts is not None and not (isinstance(opts, list) and all(isinstance(o, str) for o in opts)):
            raise ValueError(f"item {it['id']}: options must be null or a list of strings")


def write_json(path: str | Path, obj, indent: int | None = None) -> Path:
    """Write JSON atomically, with no trailing newline (like the reference manifests)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=indent)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def report_digest(label: str, items, expected: str | None) -> bool:
    got = items_digest(items)
    if expected is None:
        print(f"  {label}: items sha256 {got}")
        return True
    ok = got == expected
    status = ("matches the manifest used for the paper" if ok
              else f"DIFFERS from the manifest used for the paper ({expected})")
    print(f"  {label}: items sha256 {got} -- {status}")
    return ok


def hf_fetch(repo_id: str, filename: str, revision: str, dest_dir: str | Path,
             repo_type: str = "dataset") -> Path:
    """Download one file of a public Hugging Face repo at a pinned revision."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:                                              # pragma: no cover
        raise SystemExit("--download needs `pip install huggingface_hub`") from exc
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {repo_id}@{revision[:8]}:{filename}", flush=True)
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type,
                                revision=revision, local_dir=str(dest_dir)))


def check_sha256(path: Path, expected: str, what: str, allow_mismatch: bool = False) -> bool:
    got = sha256_file(path)
    if got == expected:
        return True
    msg = (f"{what}: sha256 {got} differs from the pinned {expected}; the outputs would not match "
           f"the manifests used for the paper")
    if not allow_mismatch:
        raise SystemExit(msg + " (pass --allow-source-mismatch to continue anyway)")
    print("  WARNING: " + msg, file=sys.stderr)
    return False


class Source:
    """Read-only view of files addressed by a relative path, in a zip archive or a directory."""

    def __init__(self, path: str | Path, prefix: str = "") -> None:
        self.path = Path(path)
        self.prefix = prefix.strip("/")
        self._zip: zipfile.ZipFile | None = None
        self._names: set[str] = set()
        self._lock = threading.Lock()          # one ZipFile handle is shared by worker threads
        if self.path.is_file():
            self._zip = zipfile.ZipFile(self.path)
            self._names = set(self._zip.namelist())

    def __repr__(self) -> str:
        kind = "zip" if self._zip else "dir"
        return f"Source({kind}:{self.path}, prefix={self.prefix!r})"

    def _member(self, rel: str) -> str:
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def exists(self, rel: str) -> bool:
        if self._zip is not None:
            return self._member(rel) in self._names
        return (self.path / self._member(rel)).is_file()

    def size(self, rel: str) -> int:
        if self._zip is not None:
            return self._zip.getinfo(self._member(rel)).file_size
        return (self.path / self._member(rel)).stat().st_size

    def read_bytes(self, rel: str) -> bytes:
        if self._zip is not None:
            with self._lock:
                return self._zip.read(self._member(rel))
        return (self.path / self._member(rel)).read_bytes()

    def install(self, rel: str, dest: str | Path, link: bool = False) -> str:
        """Place one file at ``dest`` atomically (an existing one of the right size is kept).

        Returns "present", "linked" or "written".
        """
        dest = Path(dest)
        want = self.size(rel)
        if dest.exists() and dest.stat().st_size == want:
            return "present"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.part")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        if self._zip is not None:
            with self._lock, self._zip.open(self._member(rel)) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, dest)
            return "written"
        src_path = (self.path / self._member(rel)).resolve()
        if link:
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            os.symlink(src_path, tmp)
            os.replace(tmp, dest)
            return "linked"
        shutil.copyfile(src_path, tmp)
        os.replace(tmp, dest)
        return "written"


def import_recon(repo_root: str | Path | None = None):
    """Import ``svh.tools.geometry_e.Recon`` from ``repo_root``, ``sys.path`` or the directories above this file."""
    here = Path(__file__).resolve().parent
    roots = [Path(repo_root)] if repo_root else [None, here.parent, here.parent.parent]
    for root in roots:
        if root is not None:
            if not (root / "svh" / "tools" / "geometry_e.py").is_file():
                continue
            sys.path.insert(0, str(root.resolve()))
        try:
            from svh.tools.geometry_e import Recon
            return Recon
        except ImportError:
            continue
    raise SystemExit("cannot import svh.tools.geometry_e; run from the repository root, "
                     "pass --repo-root, or put the repository on PYTHONPATH")
