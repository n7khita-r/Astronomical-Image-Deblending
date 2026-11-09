"""Stage 2: persistence diagram of the image, filtered to significant peaks.

Must return a Diagram in the "image" convention: one row per component,
birth = its peak level, death = the level where it merges into a brighter
component (birth >= death), with thresholds and lifetime cuts applied.

cripser computes a SUBLEVEL filtration (low values first), so the image must be
transformed before the call (filtration_input) and the result mapped back
(to_image_convention).

cripser conventions (checked on small arrays): locations come back as
(row, col); 0-dim homology uses 4-connectivity (pixels touching only at a
corner are separate); the component that never dies has death ~1.8e308.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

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
    """0-dim cubical persistent homology with cripser (done). Locations are (row, col)."""
    import cripser

    pairs = np.asarray(cripser.computePH(np.ascontiguousarray(array, dtype=float), maxdim=0))
    pairs = pairs[pairs[:, 0] == 0] if pairs.size else np.zeros((0, 9))
    death = pairs[:, 2].copy()
    never_dies = np.abs(death) >= 1e300  # cripser uses a huge number for "never"
    death[never_dies] = np.inf
    death_yx = pairs[:, 6:8].astype(int)
    death_yx[never_dies] = -1
    return Diagram(pairs[:, 1], death, pairs[:, 3:5].astype(int), death_yx, "filtration")


def prepared_data(image: Image, background: Background, smooth_sigma=None):
    """Background-subtracted image (optionally Gaussian smoothed) that the
    filtration runs on. Stage 3 must cut its masks from this same array, so
    the pipeline calls this function for both stages."""
    data = image.data - background.background
    if smooth_sigma:
        nan = ~np.isfinite(data)
        data = ndimage.gaussian_filter(np.where(nan, 0.0, data), float(smooth_sigma))
        data[nan] = np.nan
    return data


def filtration_input(image: Image, background: Background, smooth_sigma=None):
    """Array to give cripser so the brightest pixels enter first.
    Returns (array, info); info records what was done so it can be undone.

    Background is subtracted, the result negated (cripser adds low values
    first, we want bright first), and NaN pixels are set just above the
    largest finite value so they enter at the very end of the filtration and
    cannot create or merge any component above the detection threshold.
    """
    data = prepared_data(image, background, smooth_sigma)
    array = -data
    nan = ~np.isfinite(array)
    nan_value = None
    if nan.any():
        finite = array[~nan]
        nan_value = float(finite.max() + 1.0) if finite.size else 0.0
        array = np.where(nan, nan_value, array)
    info = {"background_subtracted": True, "negated": True, "smooth_sigma": smooth_sigma,
            "nan_value": nan_value, "n_nan": int(nan.sum())}
    return array, info


def to_image_convention(diagram: Diagram, info: dict) -> Diagram:
    """Undo the negation so birth/death are background-subtracted intensities
    (birth >= death). The never-dying component gets death = -inf here;
    apply_thresholds then raises it to the analysis threshold, which is the
    level its region (the whole island) is cut at."""
    if diagram.convention == "image":
        return diagram
    sign = -1.0 if info.get("negated", True) else 1.0
    birth, death = sign * diagram.birth, sign * diagram.death  # +inf death -> -inf
    out = Diagram(birth, death, diagram.birth_yx.copy(), diagram.death_yx.copy(), "image")
    if info.get("nan_value") is not None:  # components born on NaN pixels are not real
        out = out.subset(diagram.birth != info["nan_value"])
    return out


def _noise_at(noise, yx):
    yx = np.asarray(yx, dtype=int).reshape(-1, 2)
    if yx.size == 0:
        return np.zeros(0)
    return noise[np.clip(yx[:, 0], 0, noise.shape[0] - 1), np.clip(yx[:, 1], 0, noise.shape[1] - 1)]


def apply_thresholds(diagram: Diagram, background: Background, cfg: dict) -> Diagram:
    """Paper Sec. 3.1.1 (iii): drop components whose peak is not above
    detection_threshold x noise (noise read at the peak pixel), then raise any
    death below analysis_threshold x noise up to that value. Deaths are
    compared with the noise at the death pixel; the never-dying component uses
    the noise at its peak. Rows left with birth <= death are dropped.
    When the image is smoothed first, sigma is the smoothed image's noise."""
    det, ana = cfg["detection_threshold"], cfg["analysis_threshold"]
    noise = background.threshold_noise  # noise of the (possibly smoothed) image being thresholded
    keep = diagram.birth > det * _noise_at(noise, diagram.birth_yx)
    d = diagram.subset(keep)
    if len(d) == 0:
        return d
    never = d.death_yx[:, 0] < 0
    ref_yx = np.where(never[:, None], d.birth_yx, d.death_yx)
    floor = ana * _noise_at(noise, ref_yx)
    death = np.where(~np.isfinite(d.death) | (d.death < floor), floor, d.death)
    d = Diagram(d.birth, death, d.birth_yx, d.death_yx, d.convention)
    return d.subset(d.birth > d.death)


def lifetime_filter(diagram: Diagram, lifetime_limit=0.0, lifetime_limit_fraction=None) -> Diagram:
    """Paper Sec. 3.1.2: keep components with birth - death > lifetime_limit
    and, if given, birth / death > lifetime_limit_fraction (the peak must be
    that many times brighter than the trough where it merges)."""
    keep = (diagram.birth - diagram.death) > (lifetime_limit or 0.0)
    if lifetime_limit_fraction is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = diagram.birth / diagram.death
        # The ratio only means something for a positive trough; with death <= 0
        # (analysis threshold at or below the background) the cut is skipped.
        keep &= (diagram.death <= 0) | (ratio > lifetime_limit_fraction)
    return diagram.subset(keep)


def persistence_diagram(image: Image, background: Background, cfg: dict) -> Diagram:
    c = cfg["persistence"]
    array, info = filtration_input(image, background, c.get("smooth_sigma"))
    d = to_image_convention(compute_persistence(array), info)
    d = apply_thresholds(d, background, c)
    return lifetime_filter(d, c["lifetime_limit"], c["lifetime_limit_fraction"])
