"""Stage 5: measure every labelled source -> catalogue (DataFrame).
Measurements are done; the radio beam correction is TODO.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from druid import todo
from druid.data import Beam, Image, flux_to_mag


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


def beam_correct(catalogue: pd.DataFrame, beam: Beam) -> pd.DataFrame:
    """Radio only: corrected 'flux' (paper Eq. 5); keep the original in 'flux_uncorrected'."""
    # TODO: implement Eq. 5 with the elliptical Gaussian beam (beam.area is the
    #       beam area in pixels). Return a new DataFrame, don't modify the input.
    todo("measure.beam_correct")
