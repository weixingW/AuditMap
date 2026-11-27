"""VSI-Bench loading and frozen development subsets, balanced over the eight merged task types and spread across
the three video sources.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

from .score import merged_task_name

DATASETS = ("arkitscenes", "scannet", "scannetpp")


@dataclass
class Item:
    id: int
    dataset: str
    scene_name: str
    question_type: str
    question: str
    ground_truth: str
    options: list[str] | None = None

    @property
    def merged_type(self) -> str:
        return merged_task_name(self.question_type)

    @property
    def video_key(self) -> str:
        return f"{self.dataset}/{self.scene_name}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_all(path: str | Path) -> list[Item]:
    items = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            items.append(Item(
                id=d["id"], dataset=d["dataset"], scene_name=str(d["scene_name"]),
                question_type=d["question_type"], question=d["question"],
                ground_truth=str(d["ground_truth"]), options=d.get("options"),
            ))
    return items


def build_balanced_subset(items: list[Item], per_type: int = 25,
                          seed: int = 20260821) -> list[Item]:
    """Draw `per_type` items per merged task type, round-robin over the video sources."""
    rng = random.Random(seed)

    by_type_ds: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_type_ds[it.merged_type][it.dataset].append(it)

    chosen: list[Item] = []
    for mtype in sorted(by_type_ds):
        pools = {}
        for ds in DATASETS:
            pool = list(by_type_ds[mtype].get(ds, []))
            rng.shuffle(pool)
            pools[ds] = pool

        picked: list[Item] = []
        while len(picked) < per_type and any(pools[ds] for ds in DATASETS):
            for ds in DATASETS:
                if len(picked) >= per_type:
                    break
                if pools[ds]:
                    picked.append(pools[ds].pop())
        chosen.extend(picked)

    chosen.sort(key=lambda i: (i.merged_type, i.dataset, i.id))
    return chosen


def build_video_slice(items: list[Item], n_videos: int = 20, per_type: int = 3,
                      seed: int = 20260821) -> tuple[list[Item], list[str]]:
    """A slice defined by video count: videos with the widest task-type coverage, spread across sources, then
    `per_type` questions per task type from those videos."""
    rng = random.Random(seed)

    by_vid: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_vid[it.video_key].append(it)

    coverage = {vk: len({i.merged_type for i in v}) for vk, v in by_vid.items()}

    chosen_videos: list[str] = []
    per_ds = max(1, n_videos // len(DATASETS))
    for ds in DATASETS:
        cands = sorted((vk for vk in by_vid if vk.startswith(ds + "/")),
                       key=lambda k: (-coverage[k], k))
        chosen_videos.extend(cands[:per_ds])
    if len(chosen_videos) < n_videos:
        rest = sorted((vk for vk in by_vid if vk not in chosen_videos),
                      key=lambda k: (-coverage[k], k))
        chosen_videos.extend(rest[:n_videos - len(chosen_videos)])
    chosen_videos = sorted(chosen_videos[:n_videos])

    pool = [it for vk in chosen_videos for it in by_vid[vk]]
    by_type: dict[str, list[Item]] = defaultdict(list)
    for it in pool:
        by_type[it.merged_type].append(it)

    picked: list[Item] = []
    for mtype in sorted(by_type):
        cand = list(by_type[mtype])
        rng.shuffle(cand)
        # Spread across videos before repeating one.
        seen_vid: set[str] = set()
        spread = [c for c in cand if not (c.video_key in seen_vid
                                          or seen_vid.add(c.video_key))]
        remainder = [c for c in cand if c not in spread]
        picked.extend((spread + remainder)[:per_type])

    picked.sort(key=lambda i: (i.merged_type, i.dataset, i.id))
    return picked, chosen_videos


def pick_videos(items: list[Item], n_videos: int) -> list[str]:
    """Choose `n_videos` videos covering as many question types as possible.

    ScanNet / ScanNet++ / ArkitScenes are weighted 2:2:1, since ArkitScenes has no appearance-order questions.
    """
    by_vid: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_vid[it.video_key].append(it)
    cov = {v: len({i.merged_type for i in q}) for v, q in by_vid.items()}

    weights = {"scannet": 2, "scannetpp": 2, "arkitscenes": 1}
    total_w = sum(weights.values())
    quota = {ds: max(1, round(n_videos * w / total_w)) for ds, w in weights.items()}

    chosen: list[str] = []
    for ds in ("scannet", "scannetpp", "arkitscenes"):
        cands = sorted((v for v in by_vid if v.split("/")[0] == ds),
                       key=lambda v: (-cov[v], -len(by_vid[v]), v))
        chosen.extend(cands[:quota[ds]])
    chosen = chosen[:n_videos]
    if len(chosen) < n_videos:
        rest = sorted((v for v in by_vid if v not in chosen),
                      key=lambda v: (-cov[v], -len(by_vid[v]), v))
        chosen.extend(rest[:n_videos - len(chosen)])
    return sorted(chosen)


def build_balanced_from_videos(items: list[Item], videos: list[str],
                               per_type: int | None = None,
                               seed: int = 20260821
                               ) -> tuple[list[Item], int]:
    """(questions, per_type) with an equal number per type from the given videos; `per_type` None means the
    largest the scarcest type allows."""
    rng = random.Random(seed)
    allowed = set(videos)
    pool = [it for it in items if it.video_key in allowed]

    by_type: dict[str, list[Item]] = defaultdict(list)
    for it in pool:
        by_type[it.merged_type].append(it)

    if per_type is None:
        per_type = min(len(v) for v in by_type.values()) if by_type else 0

    picked: list[Item] = []
    for mtype in sorted(by_type):
        cand = list(by_type[mtype])
        rng.shuffle(cand)
        # Spread across videos before repeating one.
        seen: set[str] = set()
        spread = [c for c in cand if not (c.video_key in seen or seen.add(c.video_key))]
        remainder = [c for c in cand if c not in spread]
        picked.extend((spread + remainder)[:per_type])

    picked.sort(key=lambda i: (i.merged_type, i.dataset, i.id))
    return picked, per_type


def subset_stats(subset: list[Item]) -> dict:
    by_type = defaultdict(int)
    by_type_ds = defaultdict(lambda: defaultdict(int))
    for it in subset:
        by_type[it.merged_type] += 1
        by_type_ds[it.merged_type][it.dataset] += 1
    return {
        "n_items": len(subset),
        "n_videos": len({it.video_key for it in subset}),
        "per_type": dict(sorted(by_type.items())),
        "per_type_dataset": {k: dict(sorted(v.items()))
                             for k, v in sorted(by_type_ds.items())},
        "videos_per_dataset": {
            ds: len({it.scene_name for it in subset if it.dataset == ds})
            for ds in DATASETS
        },
    }


def write_manifest(subset: list[Item], path: str | Path, seed: int,
                   per_type: int, source_file: str,
                   name: str | None = None,
                   videos: list[str] | None = None) -> dict:
    """Freeze the subset as a manifest; the file is the experimental condition."""
    stats = subset_stats(subset)
    manifest = {
        "name": name or Path(path).stem,
        "videos": list(videos) if videos else sorted({i.video_key for i in subset}),
        "seed": seed,
        "per_type": per_type,
        "source_file": source_file,
        "stats": stats,
        "item_ids": [it.id for it in subset],
        "items": [it.to_dict() for it in subset],
    }
    Path(path).write_text(json.dumps(manifest, indent=1))
    return manifest


def load_manifest(path: str | Path) -> list[Item]:
    d = json.loads(Path(path).read_text())
    return [Item(**it) for it in d["items"]]
