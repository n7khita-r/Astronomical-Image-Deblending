"""Stage 1: background and noise maps.

Must return a Background whose `background` and `noise` (1-sigma, > 0) maps
have the same shape as the image. Tested in tests/test_stages.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from druid import todo
from druid.data import Image


@dataclass
class Background:
    background: np.ndarray
    noise: np.ndarray
    method: str


# Each estimator takes 1-D pixel values and returns (location, 1-sigma scale).
def rms_estimate(values):
    # TODO: mean and standard deviation (paper's 'rms' option).
    todo("background.rms_estimate")


def mad_estimate(values):
    # TODO: median and 1.4826 * median(|x - median|) (paper's 'mad' option).
    todo("background.mad_estimate")


def sigma_clipped_estimate(values, sigma=3.0, max_iters=5):
    # TODO: iterative sigma clipping (SExtractor style); check against
    #       astropy.stats.sigma_clipped_stats.
    todo("background.sigma_clipped_estimate")


ESTIMATORS = {"rms": rms_estimate, "mad": mad_estimate, "sigma_clip": sigma_clipped_estimate}


def box_statistics(data, box_size, estimator):
    """Run `estimator` on each box_size x box_size box -> (location grid, scale grid)."""
    # TODO: tile the image into boxes (handle the ragged edge and NaNs).
    todo("background.box_statistics")


def interpolate_grid(grid, shape, filter_size):
    """Median-filter a box grid, then interpolate smoothly up to `shape`."""
    # TODO: median filter + smooth (e.g. bicubic) interpolation to full resolution.
    todo("background.interpolate_grid")


def estimate_background(image: Image, cfg: dict) -> Background:
    c = cfg["background"]
    est = ESTIMATORS[c["method"]]
    if c["method"] == "sigma_clip":
        est = lambda v: sigma_clipped_estimate(v, c["sigma_clip"], c["max_iters"])  # noqa: E731
    loc, scale = box_statistics(image.data, c["box_size"], est)
    return Background(interpolate_grid(loc, image.shape, c["filter_size"]),
                      interpolate_grid(scale, image.shape, c["filter_size"]), c["method"])
