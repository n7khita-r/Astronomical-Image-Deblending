"""Stage 4: turn the component hierarchy into a flat label map
(0 = background, otherwise the component id). This is the deblending step.
"""

from __future__ import annotations

import numpy as np

from druid import todo


def paint(components: dict, ids, shape):
    """Label map with the masks of `ids` painted in order (later ones win). Done."""
    labels = np.zeros(shape, dtype=int)
    for cid in ids:
        c = components[cid]
        if c.mask is not None:
            y0, y1, x0, x1 = c.bbox
            labels[y0:y1, x0:x1][c.mask] = cid
    return labels


def depth_order(components: dict):
    """Ids sorted parents-first. Done."""
    def depth(c):
        d = 0
        while c.parent is not None and c.parent in components:
            d, c = d + 1, components[c.parent]
        return d
    return sorted(components, key=lambda k: depth(components[k]))


def select_sources(components: dict, cfg: dict) -> list:
    # TODO: decide which components count as separate sources (by class /
    #       hierarchy level) so overlapping sources are split and nested
    #       substructure is not double counted.
    todo("segmentation.select_sources")


def segment(components: dict, shape, cfg: dict):
    # TODO: paint the selected sources (paint + depth_order are available);
    #       decide who owns pixels shared by a parent and its children.
    todo("segmentation.segment")
