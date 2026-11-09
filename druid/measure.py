"""Stage 5: measure every labelled source -> catalogue (DataFrame).
Includes the radio beam undersampling correction (paper Eq. 5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from druid.data import FWHM_TO_SIGMA, Beam, Image, flux_to_mag, render_source


def measure(image: Image, labels, background=None, components: dict | None = None) -> pd.DataFrame:
    """area, peak (value + position), integrated flux (+ error if a noise map is
    given), flux-weighted centroid, magnitude, sky position, hierarchy info."""
    data = np.nan_to_num(image.data - (background.background if background is not None else 0))
    ids = np.unique(labels)
    ids = ids[ids != 0]
    if len(ids) == 0:
        return pd.DataFrame(columns=["id", "x", "y", "peak_x", "peak_y", "peak", "flux", "area"])

    w = np.clip(data, 0, None)  # positive-only weights keep the centroid inside the source
    yy, xx = np.indices(data.shape)
    wsum = ndimage.sum_labels(w, labels, ids)
    peak_pos = np.array(ndimage.maximum_position(data, labels, ids), dtype=float).reshape(-1, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(wsum > 0, ndimage.sum_labels(w * xx, labels, ids) / wsum, peak_pos[:, 1])
        y = np.where(wsum > 0, ndimage.sum_labels(w * yy, labels, ids) / wsum, peak_pos[:, 0])

    cat = pd.DataFrame({
        "id": ids, "x": x, "y": y, "peak_x": peak_pos[:, 1], "peak_y": peak_pos[:, 0],
        "peak": ndimage.maximum(data, labels, ids),
        "flux": ndimage.sum_labels(data, labels, ids),
        "area": ndimage.sum_labels(np.ones_like(data), labels, ids).astype(int),
    })
    if background is not None:
        cat["flux_err"] = np.sqrt(ndimage.sum_labels(background.noise ** 2, labels, ids))
    if image.zero_point is not None:
        cat["mag"] = flux_to_mag(cat["flux"], image.zero_point)
    if image.wcs is not None:
        cat["ra"], cat["dec"] = image.wcs.pixel_to_world_values(x, y)
    if components:
        for col, attr in (("parent", "parent"), ("cls", "cls"), ("island", "island"),
                          ("birth", "birth"), ("death", "death")):
            cat[col] = [getattr(components[i], attr) if i in components else None for i in ids]
    return cat


def beam_correction_factor(mask, peak_yx, beam: Beam, bbox=(0, 0)) -> float:
    """sum(B) / sum(M * B) for a unit-flux model beam B centred on the peak
    (paper Eq. 5). `mask` may be a cropped mask whose top-left pixel sits at
    `bbox` = (y0, x0) in the image."""
    y0, x0 = bbox
    py, px = peak_yx[0] - y0, peak_yx[1] - x0
    stamp, (sy, sx) = render_source(mask.shape, px, py, 1.0, beam)  # sums to 1 before cropping
    inside = float((stamp * mask[sy, sx]).sum())
    return 1.0 / inside if inside > 0 else np.nan


def beam_correct(catalogue: pd.DataFrame, labels, beam: Beam, per_beam: bool = False) -> pd.DataFrame:
    """Radio only: corrected 'flux' (paper Eq. 5); keep the original in 'flux_uncorrected'.

    For each source a model of the restoring beam (elliptical Gaussian from
    BMAJ/BMIN/BPA) is centred on its peak. The fraction of that beam falling
    inside the source mask is how much of a point source the mask would catch;
    the flux is divided by it: S_c = S_n * sum(B) / sum(M B). This mostly
    matters for faint sources whose mask is cut off above the noise.

    M is the union of ALL source regions, not just this source's: beam that
    falls on a neighbouring source is already counted in that neighbour's
    flux, so only beam falling outside every source (flux lost below the
    analysis threshold) is made up for. With a source's own mask only, touching
    sources (e.g. filled islands) would count the shared flux twice.

    per_beam: the image is in Jy/beam, so also convert the summed pixel values
    to a flux density by dividing by the beam area in pixels (paper Eq. 4).
    """
    cat = catalogue.copy()
    if len(cat) == 0:
        return cat
    labels = np.asarray(labels)
    objects = ndimage.find_objects(labels)
    factors = []
    for cid, py, px in zip(cat["id"].astype(int), cat["peak_y"].astype(int), cat["peak_x"].astype(int)):
        sl = objects[cid - 1] if cid - 1 < len(objects) else None
        if sl is None:
            factors.append(np.nan)
            continue
        # pad the crop by the beam size so the model beam is not cut off by the bbox
        pad = int(np.ceil(5 * max(beam.major, beam.minor) * FWHM_TO_SIGMA))
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, labels.shape[0])
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, labels.shape[1])
        factors.append(beam_correction_factor(labels[y0:y1, x0:x1] > 0, (py, px), beam, (y0, x0)))
    scale = 1.0 / beam.area if per_beam else 1.0
    cat["flux_uncorrected"] = cat["flux"]
    cat["beam_correction"] = factors
    cat["flux"] = cat["flux_uncorrected"] * cat["beam_correction"] * scale
    if "flux_err" in cat:
        cat["flux_err"] = cat["flux_err"] * cat["beam_correction"] * scale
    return cat
