"""Stage 3: one Component per diagram row, with its pixel mask, its place in
the hierarchy (parent/children/island) and its class 0-4 (paper Algorithm 1).

Classes (check against the paper): 0 single-component island,
1 created by the first-destruction correction, 2 non-brightest peak in an
island (no children), 3 intermediate level (parent and children),
4 whole island (children, no parent).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from druid import todo
from druid.persistence import Diagram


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


def component_mask(data, peak_yx, level):
    """Connected region containing peak_yx where data > level (full-size bool)."""
    # TODO: threshold at `level`, label connected regions with the SAME
    #       connectivity cripser uses, keep the one containing peak_yx.
    todo("components.component_mask")


def build_masks(data, diagram: Diagram) -> dict:
    """{id: Component} with masks, one per diagram row (ids start at 1)."""
    # TODO: Component(...) per row, mask = component_mask(data, birth_yx, death).
    todo("components.build_masks")


def min_area_filter(components: dict, min_area: int) -> dict:
    # TODO: drop components smaller than min_area pixels (paper: 3 for the
    #       simulation, 5 for KiDS).
    todo("components.min_area_filter")


def link_parents(components: dict) -> dict:
    # TODO: set parent / children / island for every component
    #       (the parent is the component it merges into).
    todo("components.link_parents")


def first_destruction_correction(components: dict) -> dict:
    # TODO: paper's correction for the brightest component of each island
    #       (it never dies); new components get from_first_destruction=True.
    todo("components.first_destruction_correction")


def assign_classes(components: dict) -> dict:
    # TODO: set .cls on every component following Algorithm 1.
    todo("components.assign_classes")


def build_components(data, diagram: Diagram, cfg: dict) -> dict:
    """`data` is the background-subtracted image."""
    c = cfg["components"]
    comps = min_area_filter(build_masks(data, diagram), c["min_area"])
    comps = link_parents(comps)
    if c["first_destruction_correction"]:
        comps = first_destruction_correction(comps)
    return assign_classes(comps)


def check_hierarchy(components: dict, shape) -> list:
    """List of problems with the hierarchy (empty = fine). Used by the tests."""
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
