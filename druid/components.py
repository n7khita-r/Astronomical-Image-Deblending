"""Stage 3: one Component per diagram row, with its pixel mask, its place in
the hierarchy (parent/children/island) and its class 0-4 (paper Algorithm 1).

Classes (paper Sec. 3.1.1, Algorithm 1): 0 single-component island,
1 created by the first-destruction correction, 2 non-brightest peak in an
island (no children), 3 intermediate level (parent and children),
4 whole island (children, no parent).

A component's region is the 4-connected part of {data > death} that contains
its peak, i.e. the region it owned just before merging into a brighter one.
Superlevel-set regions are either nested or disjoint, so the regions form a
tree: the parent of a component is the smallest region (highest death level
below its own) that contains its peak.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from druid.persistence import Diagram

# Same connectivity as cripser's default (V-construction): 4-neighbours.
CONNECTIVITY = ndimage.generate_binary_structure(2, 1)


@dataclass
class Component:
    id: int
    birth: float
    death: float
    peak_yx: tuple
    death_yx: tuple | None = None
    mask: np.ndarray | None = None  # boolean, cropped to bbox
    bbox: tuple | None = None  # (y0, y1, x0, x1)
    parent: int | None = None
    children: list = field(default_factory=list)
    island: int | None = None
    cls: int | None = None
    from_first_destruction: bool = False

    @property
    def area(self):
        return int(self.mask.sum()) if self.mask is not None else 0

    def full_mask(self, shape):
        out = np.zeros(shape, bool)
        if self.mask is not None:
            y0, y1, x0, x1 = self.bbox
            out[y0:y1, x0:x1] = self.mask
        return out

    def set_mask(self, full):
        """Store a full-size boolean mask, cropped to its bounding box."""
        ys, xs = np.nonzero(full)
        if len(ys) == 0:
            self.mask, self.bbox = None, None
            return
        self.bbox = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        self.mask = full[self.bbox[0]:self.bbox[1], self.bbox[2]:self.bbox[3]].copy()

    def contains(self, yx) -> bool:
        if self.mask is None:
            return False
        y, x = yx
        y0, y1, x0, x1 = self.bbox
        return y0 <= y < y1 and x0 <= x < x1 and bool(self.mask[y - y0, x - x0])


def _region(data, peak_yx, level, window=32):
    """(cropped mask, bbox) of the connected region of data > level around the
    peak. Labels only a window around the peak and grows the window while the
    region touches its border, so small components stay cheap on big images."""
    ny, nx = data.shape
    py, px = int(peak_yx[0]), int(peak_yx[1])
    if not (0 <= py < ny and 0 <= px < nx) or not data[py, px] > level:
        return None, None
    half = window
    while True:
        y0, y1 = max(py - half, 0), min(py + half + 1, ny)
        x0, x1 = max(px - half, 0), min(px + half + 1, nx)
        lab, _ = ndimage.label(data[y0:y1, x0:x1] > level, structure=CONNECTIVITY)
        region = lab == lab[py - y0, px - x0]
        whole = y0 == 0 and x0 == 0 and y1 == ny and x1 == nx
        touches = ((y0 > 0 and region[0].any()) or (y1 < ny and region[-1].any()) or
                   (x0 > 0 and region[:, 0].any()) or (x1 < nx and region[:, -1].any()))
        if whole or not touches:
            break
        half *= 2
    ys, xs = np.nonzero(region)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return region[by0:by1, bx0:bx1].copy(), (y0 + by0, y0 + by1, x0 + bx0, x0 + bx1)


def component_mask(data, peak_yx, level):
    """Connected region containing peak_yx where data > level (full-size bool)."""
    out = np.zeros(np.shape(data), bool)
    mask, bbox = _region(np.asarray(data, float), peak_yx, level)
    if mask is not None:
        y0, y1, x0, x1 = bbox
        out[y0:y1, x0:x1] = mask
    return out


def _make(cid, data, birth, death, peak_yx, death_yx=None, **kw) -> Component:
    c = Component(cid, float(birth), float(death), tuple(int(v) for v in peak_yx),
                  None if death_yx is None or death_yx[0] < 0 else tuple(int(v) for v in death_yx), **kw)
    c.mask, c.bbox = _region(data, c.peak_yx, c.death)
    if c.bbox is not None:
        c.bbox = tuple(int(v) for v in c.bbox)
    return c


def build_masks(data, diagram: Diagram) -> dict:
    """{id: Component} with masks, one per diagram row (ids start at 1,
    brightest peak first)."""
    data = np.asarray(data, float)
    order = np.argsort(-diagram.birth, kind="stable")
    comps = {}
    for cid, i in enumerate(order, start=1):
        comps[cid] = _make(cid, data, diagram.birth[i], diagram.death[i],
                           diagram.birth_yx[i], diagram.death_yx[i])
    return comps


def min_area_filter(components: dict, min_area: int) -> dict:
    """Drop components smaller than min_area pixels (paper: 3 for the
    simulation and radio, 5 for KiDS). Run before linking, so dropped
    components never appear in the hierarchy."""
    return {k: c for k, c in components.items() if c.mask is not None and c.area >= (min_area or 0)}


def link_parents(components: dict) -> dict:
    """Set parent / children / island for every component.

    The parent is the component with the highest death level strictly below
    this one's whose region contains this one's peak (the smallest enclosing
    region). The island is the id of the root of the tree."""
    comps = list(components.values())
    for c in comps:
        c.parent, c.children, c.island = None, [], None
    if not comps:
        return components
    ids = np.array([c.id for c in comps])
    death = np.array([c.death for c in comps])
    bbox = np.array([c.bbox for c in comps])
    for c in comps:
        py, px = c.peak_yx
        cand = np.nonzero((death < c.death) & (bbox[:, 0] <= py) & (py < bbox[:, 1]) &
                          (bbox[:, 2] <= px) & (px < bbox[:, 3]))[0]
        for j in cand[np.argsort(-death[cand], kind="stable")]:  # smallest region first
            if components[ids[j]].contains(c.peak_yx):
                c.parent = int(ids[j])
                break
    for c in comps:
        if c.parent is not None:
            components[c.parent].children.append(c.id)
    for c in comps:
        root = c
        while root.parent is not None:
            root = components[root.parent]
        c.island = root.id
    return components


def first_destruction_correction(components: dict, data, mode="all") -> dict:
    """Paper's correction for the first destruction (CFD).

    A component that has absorbed others has a region that also covers them,
    so its own peak has no region of its own (for the brightest peak of an
    island the region is the whole island, because it never dies). For each
    such component we add a new one with the same peak, cut at the level of its
    FIRST destruction, i.e. the highest death among its direct children: the
    region the peak owned just before it swallowed its first neighbour.

    mode: "all" corrects every component with children (also intermediate,
    class 3 ones, whose peaks would otherwise be lost as sources);
    "brightest" only corrects island roots, as written in the paper text.
    New components get from_first_destruction=True and become a child of the
    component they were split from.
    """
    if mode in (False, None, "none"):
        return components
    data = np.asarray(data, float)
    next_id = max(components, default=0) + 1
    new = {}
    for c in list(components.values()):
        if not c.children or c.from_first_destruction:
            continue
        if mode == "brightest" and c.parent is not None:
            continue
        first = max((components[k] for k in c.children), key=lambda k: k.death)
        cfd = _make(next_id, data, c.birth, first.death, c.peak_yx, first.death_yx,
                    parent=c.id, island=c.island, from_first_destruction=True)
        if cfd.mask is None:
            continue
        new[next_id] = cfd
        c.children.append(next_id)
        next_id += 1
    components.update(new)
    return components


def assign_classes(components: dict) -> dict:
    """Paper Algorithm 1."""
    for c in components.values():
        if not c.children:
            c.cls = 0 if c.parent is None else 2
        else:
            c.cls = 4 if c.parent is None else 3
        if c.from_first_destruction:
            c.cls = 1
    return components


def build_components(data, diagram: Diagram, cfg: dict) -> dict:
    """`data` is the background-subtracted image (the same array the
    persistence diagram was computed on)."""
    c = cfg["components"]
    comps = min_area_filter(build_masks(data, diagram), c["min_area"])
    comps = link_parents(comps)
    mode = c["first_destruction_correction"]
    mode = {True: "all", False: "none", None: "none"}.get(mode, mode)
    if mode != "none":
        comps = first_destruction_correction(comps, data, mode)
    return assign_classes(comps)


def check_hierarchy(components: dict, shape) -> list:
    """List of problems with the hierarchy (empty = fine), for checking results."""
    problems = []
    for c in components.values():
        if c.parent is not None:
            p = components.get(c.parent)
            if p is None:
                problems.append(f"{c.id}: parent {c.parent} missing")
                continue
            if c.id not in p.children:
                problems.append(f"{c.id}: not in parent's children")
            if np.any(c.full_mask(shape) & ~p.full_mask(shape)):
                problems.append(f"{c.id}: mask not inside parent's mask")
        for k in c.children:
            if k not in components or components[k].parent != c.id:
                problems.append(f"{c.id}: child {k} does not point back")
    return problems
