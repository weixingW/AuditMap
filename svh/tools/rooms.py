"""Rooms of a reconstruction: the floor plan cut at its doorways (SVH_ROOMS=1). Experimental; not used by the
released configurations.

On 10 cm floor cells: walls are confident points 1.0-1.9 m up (doorway lintels are higher, furniture lower);
interior is low points plus the camera path, minus walls; rooms are interior cores >= R_CORE from any wall, grown
back and merged when small or joined by an opening wider than OPEN_M. Named R1, R2, ... in camera-visit order.
"""
from __future__ import annotations

import numpy as np

CELL = 0.10
WALL_LO, WALL_HI, LOW_HI = 1.0, 1.9, 1.0
R_CORE, MIN_CORE_M2, MIN_ROOM_M2, OPEN_M = 0.5, 0.5, 2.0, 1.6
MAX_SNAP_M = 0.6            # a point this close to a room (e.g. on its wall) belongs to it
MIN_VISIT_FRAMES = 3        # shorter camera runs (a glance through a doorway) are not a visit


class RoomMap:
    def __init__(self, labels: np.ndarray, lo: np.ndarray, cam_room: np.ndarray, times: np.ndarray):
        self.labels, self.lo, self.cell = labels, np.asarray(lo, float), CELL
        self.n = int(labels.max())
        self.cam_room = cam_room
        self.visits = _visits(cam_room, times)

    def _ix(self, xy: np.ndarray):
        ny, nx = self.labels.shape
        iy = np.floor((xy[..., 1] - self.lo[1]) / CELL).astype(int)
        ix = np.floor((xy[..., 0] - self.lo[0]) / CELL).astype(int)
        return iy, ix, (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)

    def room_of(self, room_xyz) -> str | None:
        """The room of a room-frame point [x, y, z], or None when it lies outside every room."""
        p = np.asarray(room_xyz, float)[:2]
        iy, ix, ok = self._ix(p)
        if ok and self.labels[iy, ix] > 0:
            return f"R{int(self.labels[iy, ix])}"
        r = int(np.ceil(MAX_SNAP_M / CELL))
        ny, nx = self.labels.shape
        y0, y1, x0, x1 = max(0, iy - r), min(ny, iy + r + 1), max(0, ix - r), min(nx, ix + r + 1)
        if y0 >= y1 or x0 >= x1:
            return None
        win = self.labels[y0:y1, x0:x1]
        yy, xx = np.nonzero(win)
        if len(yy) == 0:
            return None
        d = np.hypot(yy + y0 - iy, xx + x0 - ix) * CELL
        j = int(np.argmin(d))
        return f"R{int(win[yy[j], xx[j]])}" if d[j] <= MAX_SNAP_M else None

    def summary(self) -> list[dict]:
        """Each room with the times the camera is in it."""
        spans: dict[str, list] = {f"R{i}": [] for i in range(1, self.n + 1)}
        for r, a, b in self.visits:
            spans[r].append([round(a, 1), round(b, 1)])
        return [{"room": r, "camera_in_room_s": s} for r, s in spans.items()]

    def centroids(self) -> dict[str, list[float]]:
        out = {}
        for i in range(1, self.n + 1):
            yy, xx = np.nonzero(self.labels == i)
            out[f"R{i}"] = [float(self.lo[0] + (xx.mean() + 0.5) * CELL), float(self.lo[1] + (yy.mean() + 0.5) * CELL)]
        return out

    def boundary_xy(self) -> np.ndarray:
        """Room-frame xy of cells on a boundary between two rooms (for drawing)."""
        L = self.labels
        m = np.zeros_like(L, bool)
        a, b = L[:, :-1], L[:, 1:]
        m[:, :-1] |= (a > 0) & (b > 0) & (a != b)
        a, b = L[:-1, :], L[1:, :]
        m[:-1, :] |= (a > 0) & (b > 0) & (a != b)
        yy, xx = np.nonzero(m)
        return np.stack([self.lo[0] + (xx + 0.5) * CELL, self.lo[1] + (yy + 0.5) * CELL], 1)


def segment_rooms(rec, step: int = 3) -> RoomMap | None:
    """Cut the reconstruction's floor plan into rooms. `step` subsamples the point maps; None if the extent is absurd."""
    from scipy import ndimage

    P = rec.points[:, ::step, ::step].reshape(-1, 3).astype(np.float32)
    c = rec.conf[:, ::step, ::step].reshape(-1)
    Q = rec.to_room(P[c >= 128])
    cam = rec.to_room(rec.poses[:, :3, 3].astype(np.float32))
    lo = np.minimum(np.percentile(Q[:, :2], 0.5, axis=0), cam[:, :2].min(0)) - 0.3
    hi = np.maximum(np.percentile(Q[:, :2], 99.5, axis=0), cam[:, :2].max(0)) + 0.3
    nx, ny = int(np.ceil((hi[0] - lo[0]) / CELL)) + 1, int(np.ceil((hi[1] - lo[1]) / CELL)) + 1
    if nx * ny > 2_000_000:
        return None

    def ix(xy):
        return (np.clip(np.floor((xy[:, 1] - lo[1]) / CELL).astype(int), 0, ny - 1),
                np.clip(np.floor((xy[:, 0] - lo[0]) / CELL).astype(int), 0, nx - 1))

    whi = min(WALL_HI, rec.ceiling - rec.floor - 0.3)
    wcnt = np.zeros((ny, nx), np.int32)
    m = (Q[:, 2] >= WALL_LO) & (Q[:, 2] <= whi)
    np.add.at(wcnt, ix(Q[m, :2]), 1)
    wall = ndimage.binary_closing(wcnt >= 3, np.ones((3, 3), bool))
    low = np.zeros((ny, nx), bool)
    low[ix(Q[Q[:, 2] < LOW_HI, :2])] = True
    low = ndimage.binary_fill_holes(ndimage.binary_closing(low, np.ones((5, 5), bool)))
    path = np.concatenate([np.linspace(cam[i, :2], cam[i + 1, :2], 10) for i in range(len(cam) - 1)]
                          + [cam[-1:, :2]])
    campath = np.zeros((ny, nx), bool)
    campath[ix(path)] = True
    interior = (low & ~wall) | ndimage.binary_dilation(campath, iterations=2)

    dist = ndimage.distance_transform_edt(interior) * CELL
    lab, n = ndimage.label(dist >= R_CORE)
    if n == 0:
        lab, n = ndimage.label(interior)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * CELL * CELL
    keep = [i + 1 for i in range(n) if sizes[i] >= MIN_CORE_M2] or [int(np.argmax(sizes)) + 1]
    seeds = np.zeros_like(lab)
    for k, i in enumerate(keep, 1):
        seeds[lab == i] = k
    rooms = _merge(_grow(seeds, interior))

    cam_lab = _label_at(rooms, ix(cam[:, :2]))
    # Name by first camera visit; rooms the camera never enters follow, largest first.
    order = list(dict.fromkeys(int(x) for x in cam_lab if x > 0))
    rest = sorted((i for i in range(1, int(rooms.max()) + 1) if i not in order), key=lambda i: -(rooms == i).sum())
    remap = np.zeros(int(rooms.max()) + 1, np.int32)
    for k, i in enumerate(order + rest, 1):
        remap[i] = k
    return RoomMap(remap[rooms], lo, remap[cam_lab], np.asarray(rec.timestamps, float))


def _grow(seeds, interior):
    from scipy import ndimage
    lab = seeds.copy()
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    while True:
        grown = ndimage.grey_dilation(lab, footprint=cross)
        new = (lab == 0) & interior & (grown > 0)
        if not new.any():
            return lab
        lab[new] = grown[new]


def _shared(lab) -> dict:
    """(a, b) -> number of 4-neighbour cell pairs on their common boundary."""
    out: dict = {}
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        m = (a > 0) & (b > 0) & (a != b)
        pa, pb = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        for k, v in zip(*np.unique(np.stack([pa, pb], 1), axis=0, return_counts=True)) if m.any() else ():
            out[(int(k[0]), int(k[1]))] = out.get((int(k[0]), int(k[1])), 0) + int(v)
    return out


def _merge(lab):
    while True:
        ids = [int(i) for i in np.unique(lab) if i > 0]
        if len(ids) <= 1:
            break
        area = {i: float((lab == i).sum()) * CELL * CELL for i in ids}
        adj = _shared(lab)
        small = sorted((i for i in ids if area[i] < MIN_ROOM_M2), key=lambda i: area[i])
        pair = None
        if small:
            i = small[0]
            nb = [(v, k) for k, v in adj.items() if i in k]
            if not nb:
                lab[lab == i] = 0
                continue
            k = max(nb)[1]
            pair = (k[0] if k[1] == i else k[1], i)
        else:
            wide = [(v, k) for k, v in adj.items() if v * CELL > OPEN_M]
            if wide:
                pair = max(wide)[1]
        if pair is None:
            break
        lab[lab == pair[1]] = pair[0]
    out = np.zeros_like(lab)
    for k, i in enumerate([i for i in np.unique(lab) if i > 0], 1):
        out[lab == i] = k
    return out


def _label_at(rooms, idx):
    from scipy import ndimage
    yy, xx = idx
    lab = rooms[yy, xx].copy()
    if (lab == 0).any() and rooms.max() > 0:
        _, (iy, ix) = ndimage.distance_transform_edt(rooms == 0, return_indices=True)
        z = lab == 0
        lab[z] = rooms[iy[yy[z], xx[z]], ix[yy[z], xx[z]]]
    return lab


def _visits(cam_room, times) -> list[tuple[str, float, float]]:
    """Camera runs per room, (room, t_start, t_end); runs shorter than MIN_VISIT_FRAMES join their neighbour."""
    runs: list[list[int]] = []
    for k, r in enumerate(int(x) for x in cam_room):
        if runs and runs[-1][0] == r:
            runs[-1][2] = k
        else:
            runs.append([r, k, k])
    while len(runs) > 1:
        j = next((j for j, (_, a, b) in enumerate(runs) if b - a + 1 < MIN_VISIT_FRAMES), None)
        if j is None:
            break
        if j > 0:
            runs[j - 1][2] = runs[j][2]
        else:
            runs[1][1] = runs[0][1]
        runs.pop(j)
        k = 0
        while k < len(runs) - 1:
            if runs[k][0] == runs[k + 1][0]:
                runs[k][2] = runs[k + 1][2]
                runs.pop(k + 1)
            else:
                k += 1
    return [(f"R{r}", float(times[a]), float(times[b])) for r, a, b in runs if r > 0]
