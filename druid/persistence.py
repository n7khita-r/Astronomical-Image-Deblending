"""Stage 2: persistence diagram of the image, filtered to significant peaks.

Must return a Diagram in the "image" convention: one row per component,
birth = its peak level, death = the level where it merges into a brighter
component (birth >= death), with thresholds and lifetime cuts applied.

cripser computes a SUBLEVEL filtration (low values first), so the image must be
transformed before the call (filtration_input) and the result mapped back
(to_image_convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from druid import todo
from druid.background import Background
from druid.data import Image


@dataclass
class Diagram:
    birth: np.ndarray
    death: np.ndarray  # +/-inf for the component that never dies
    birth_yx: np.ndarray  # (n, 2) pixel of the peak
    death_yx: np.ndarray  # (n, 2) pixel where it merges; -1 if it never dies
    convention: str = "filtration"  # "filtration" (raw cripser) or "image"

    def __len__(self):
        return len(self.birth)

    @property
    def lifetime(self):
        return np.abs(self.birth - self.death)

    def subset(self, keep):
        return Diagram(self.birth[keep], self.death[keep], self.birth_yx[keep],
                       self.death_yx[keep], self.convention)


def compute_persistence(array) -> Diagram:
    """0-dim cubical persistent homology with cripser (done). Locations are (row, col);
    tests/test_stages.py::test_cripser_axis_order checks that."""
    import cripser

    pairs = np.asarray(cripser.computePH(np.ascontiguousarray(array, dtype=float), maxdim=0))
    pairs = pairs[pairs[:, 0] == 0] if pairs.size else np.zeros((0, 9))
    death = pairs[:, 2].copy()
    never_dies = np.abs(death) >= 1e300  # cripser uses a huge number for "never"
    death[never_dies] = np.inf
    death_yx = pairs[:, 6:8].astype(int)
    death_yx[never_dies] = -1
    return Diagram(pairs[:, 1], death, pairs[:, 3:5].astype(int), death_yx, "filtration")


def filtration_input(image: Image, background: Background):
    """Array to give cripser so the brightest pixels enter first.
    Returns (array, info); info records what was done so it can be undone."""
    # TODO: subtract the background, negate, push NaNs to the end of the
    #       filtration; record all of it in `info`.
    todo("persistence.filtration_input")


def to_image_convention(diagram: Diagram, info: dict) -> Diagram:
    # TODO: undo the transforms in `info` so birth/death are image intensities;
    #       set convention="image". Decide what the never-dying component's
    #       death should be (e.g. the analysis threshold).
    todo("persistence.to_image_convention")


def apply_thresholds(diagram: Diagram, background: Background, cfg: dict) -> Diagram:
    # TODO: keep peaks with birth > detection_threshold * noise (at the peak);
    #       treat deaths below analysis_threshold * noise (paper Sec. 3).
    todo("persistence.apply_thresholds")


def lifetime_filter(diagram: Diagram, lifetime_limit=0.0, lifetime_limit_fraction=None) -> Diagram:
    # TODO: drop components with birth - death < lifetime_limit, and the
    #       paper's fractional peak-to-trough cut (lifetime_limit_fraction).
    todo("persistence.lifetime_filter")


def persistence_diagram(image: Image, background: Background, cfg: dict) -> Diagram:
    c = cfg["persistence"]
    array, info = filtration_input(image, background)
    d = to_image_convention(compute_persistence(array), info)
    d = apply_thresholds(d, background, c)
    return lifetime_filter(d, c["lifetime_limit"], c["lifetime_limit_fraction"])
