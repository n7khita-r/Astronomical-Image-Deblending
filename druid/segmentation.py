"""Stage 4: turn the component hierarchy into a flat label map
(0 = background, otherwise the component id). This is the deblending step.

Which components count as sources is chosen by class, as in the paper:
classes 0, 1 and 2 are the leaves of the hierarchy (isolated sources, the
brightest peak of each blend after the first-destruction correction, and the
other peaks of a blend). Their regions never overlap, so painting them gives
a deblended map. Class 3 and 4 regions are the larger structures that contain
them; including them labels the rest of each island with the enclosing
component (children are painted last, so they keep their own pixels).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DEFAULT_CLASSES = (0, 1, 2)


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
    """Ids of the components that count as sources.

    cfg["segmentation"]["include_classes"]: list of classes to keep; null keeps
    every class (the full hierarchy). Default config is [0, 1, 2], which is
    what the paper uses for point sources and KiDS."""
    classes = cfg.get("segmentation", {}).get("include_classes", list(DEFAULT_CLASSES))
    if classes is None:
        return list(components)
    classes = set(classes)
    return [k for k, c in components.items() if c.cls in classes]


def fill_islands(labels, components: dict, data=None):
    """Give every unlabelled pixel inside an island (the root region) to one
    of the sources in that same island. Leaf regions stop at the saddle level
    between peaks, so without this the faint emission between and around
    blended sources belongs to nobody.

    With `data` (the image the components were cut from), each pixel goes to
    the source whose hill it sits on (steepest ascent, see `_flood`), so the
    boundaries follow the valleys in the emission. Without `data`, each pixel
    simply goes to the nearest source pixel (straight-line boundaries)."""
    out = labels.copy()
    for root in (c for c in components.values() if c.parent is None and c.mask is not None):
        y0, y1, x0, x1 = root.bbox
        lab = out[y0:y1, x0:x1]
        missing = root.mask & (lab == 0)
        own = root.mask & (lab > 0)  # only this island's labels (the bbox may hold others)
        if not missing.any() or not own.any():
            continue
        if data is None:
            _, (iy, ix) = ndimage.distance_transform_edt(~own, return_indices=True)
            lab[missing] = lab[iy[missing], ix[missing]]
        else:
            lab[missing] = _flood(np.asarray(data, float)[y0:y1, x0:x1], np.where(own, lab, 0), root.mask)[missing]
    return out


def _flood(data, markers, island):
    """Catchment basins by steepest ascent: every unclaimed island pixel
    follows its brightest brighter neighbour (8-connected, inside the island)
    uphill until it lands on a source, and joins that source. So a pixel
    belongs to the peak whose hill it sits on, and boundaries run along the
    valleys and down the slopes, not wherever two growing fronts happen to
    meet. Pixels whose climb ends on a peak that is not a source (one removed
    by the lifetime or area cuts) go to the nearest source instead."""
    ny, nx = markers.shape
    vals = np.where(island & np.isfinite(data), data, -np.inf)
    idx = np.arange(ny * nx).reshape(ny, nx)
    best_val, ptr = vals.copy(), idx.copy()
    padded_v = np.pad(vals, 1, constant_values=-np.inf)
    padded_i = np.pad(idx, 1, constant_values=0)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            v = padded_v[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            better = v > best_val
            best_val = np.where(better, v, best_val)
            ptr = np.where(better, padded_i[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx], ptr)
    ptr = ptr.ravel()
    ptr[markers.ravel() > 0] = idx.ravel()[markers.ravel() > 0]  # sources are where climbs stop
    while True:  # pointer jumping: each pass doubles how far every pixel has climbed
        nxt = ptr[ptr]
        if np.array_equal(nxt, ptr):
            break
        ptr = nxt
    out = markers.ravel()[ptr].reshape(ny, nx)
    stuck = island & (out == 0)
    if stuck.any():
        _, (iy, ix) = ndimage.distance_transform_edt(markers == 0, return_indices=True)
        out[stuck] = markers[iy[stuck], ix[stuck]]
    return out


def segment(components: dict, shape, cfg: dict, data=None):
    """Paint the selected sources parents-first, so a nested component owns
    its pixels and the enclosing component keeps only what is left. With
    segmentation.fill_islands, island pixels outside every selected region are
    shared out between the sources in the same island (watershed on `data`
    if given, else nearest source)."""
    selected = set(select_sources(components, cfg))
    labels = paint(components, [k for k in depth_order(components) if k in selected], shape)
    if cfg.get("segmentation", {}).get("fill_islands"):
        labels = fill_islands(labels, components, data)
    return labels
