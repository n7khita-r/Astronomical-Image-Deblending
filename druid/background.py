"""Stage 1: background and noise maps.

Must return a Background whose `background` and `noise` (1-sigma, > 0) maps
have the same shape as the image.

The image is cut into box_size x box_size boxes, one (location, scale) pair is
estimated per box with the chosen estimator, the coarse grid is median
filtered (to suppress boxes contaminated by bright sources) and then
interpolated back to full resolution with a bicubic spline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import interpolate, ndimage

from druid.data import Image

MAD_TO_SIGMA = 1.4826  # 1 / Phi^-1(3/4): makes the MAD a 1-sigma estimate for Gaussian noise


@dataclass
class Background:
    background: np.ndarray
    noise: np.ndarray  # 1-sigma noise of the image itself (flux errors, residuals)
    method: str
    # 1-sigma noise of the image the peaks are found on, if that image is
    # smoothed (persistence.smooth_sigma). Smoothing lowers the pixel noise
    # several times, so thresholds in "sigma" must use this one.
    detection_noise: np.ndarray | None = None

    @property
    def threshold_noise(self):
        return self.noise if self.detection_noise is None else self.detection_noise


# Each estimator takes 1-D pixel values and returns (location, 1-sigma scale).
def rms_estimate(values):
    """Mean and standard deviation (paper Eq. 1, the 'rms' option)."""
    v = _finite(values)
    if v.size == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std())


def mad_estimate(values):
    """Median and 1.4826 * median(|x - median|) (paper Eq. 2, the 'mad' option)."""
    v = _finite(values)
    if v.size == 0:
        return np.nan, np.nan
    med = np.median(v)
    return float(med), float(MAD_TO_SIGMA * np.median(np.abs(v - med)))


def sigma_clipped_estimate(values, sigma=3.0, max_iters=5):
    """Iteratively drop pixels more than `sigma` standard deviations from the
    median until nothing changes (or max_iters), then return the mean and
    standard deviation of what is left. Same convention as
    astropy.stats.sigma_clipped_stats (centre = median, std = population std)."""
    v = _finite(values)
    if v.size == 0:
        return np.nan, np.nan
    for _ in range(int(max_iters) if max_iters else 1000):
        med, std = np.median(v), v.std()
        keep = np.abs(v - med) <= sigma * std
        if keep.all() or keep.sum() < 2:
            break
        v = v[keep]
    return float(v.mean()), float(v.std())


ESTIMATORS = {"rms": rms_estimate, "mad": mad_estimate, "sigma_clip": sigma_clipped_estimate}


def _finite(values):
    v = np.asarray(values, dtype=float).ravel()
    return v[np.isfinite(v)]


def _box_edges(n, box_size):
    """Box boundaries along one axis. A leftover strip smaller than half a box
    is merged into the last box so no box is tiny (and noisy)."""
    box_size = max(1, min(int(box_size), n))
    edges = list(range(0, n, box_size)) + [n]
    if len(edges) > 2 and edges[-1] - edges[-2] < box_size / 2:
        del edges[-2]
    return np.array(edges)


def box_statistics(data, box_size, estimator):
    """Run `estimator` on each box_size x box_size box -> (location grid, scale grid).

    Boxes with no finite pixels get NaN; they are filled from their neighbours
    in `interpolate_grid`. The box centres are attached to the returned grids
    as `loc.centres = (yc, xc)` via a small ndarray subclass so the
    interpolation knows where each value belongs, even with a ragged last box.
    """
    data = np.asarray(data, dtype=float)
    ye, xe = _box_edges(data.shape[0], box_size), _box_edges(data.shape[1], box_size)
    loc = np.full((len(ye) - 1, len(xe) - 1), np.nan)
    scale = np.full_like(loc, np.nan)
    for i, (y0, y1) in enumerate(zip(ye[:-1], ye[1:])):
        for j, (x0, x1) in enumerate(zip(xe[:-1], xe[1:])):
            loc[i, j], scale[i, j] = estimator(data[y0:y1, x0:x1])
    centres = (0.5 * (ye[:-1] + ye[1:]) - 0.5, 0.5 * (xe[:-1] + xe[1:]) - 0.5)
    return GridWithCentres.wrap(loc, centres), GridWithCentres.wrap(scale, centres)


class GridWithCentres(np.ndarray):
    """A box grid that remembers the pixel coordinates of its box centres."""

    centres = None

    @classmethod
    def wrap(cls, grid, centres):
        out = np.asarray(grid).view(cls)
        out.centres = centres
        return out

    def __array_finalize__(self, obj):
        self.centres = getattr(obj, "centres", None)


def _fill_nans(grid):
    """Replace NaN boxes with the value of the nearest finite box."""
    bad = ~np.isfinite(grid)
    if not bad.any():
        return grid
    if bad.all():
        raise ValueError("no finite pixels in the image; cannot estimate a background")
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return grid[tuple(idx)]


def interpolate_grid(grid, shape, filter_size):
    """Median-filter a box grid, then interpolate smoothly up to `shape`.

    Uses a bicubic spline through the box centres (lower order when the grid
    is too small for cubic). Outside the outermost box centres the value is
    held constant, which avoids wild spline extrapolation at the image edges.
    The result is clipped to the range of the (filtered) box values: a cubic
    spline overshoots next to sharp steps, which can push a noise map towards
    zero and make every pixel there look like a huge detection.
    """
    centres = getattr(grid, "centres", None)
    grid = _fill_nans(np.asarray(grid, dtype=float))
    if filter_size and filter_size > 1 and min(grid.shape) > 1:
        grid = ndimage.median_filter(grid, size=int(filter_size), mode="nearest")
    if centres is None:  # a plain grid: assume evenly spaced boxes covering the image
        centres = tuple((np.arange(n) + 0.5) * (s / n) - 0.5 for n, s in zip(grid.shape, shape))
    yc, xc = (np.asarray(c, dtype=float) for c in centres)
    if grid.size == 1:
        return np.full(shape, grid.item())
    yy = np.clip(np.arange(shape[0]), yc[0], yc[-1])
    xx = np.clip(np.arange(shape[1]), xc[0], xc[-1])
    if len(yc) == 1 or len(xc) == 1:  # a single row/column of boxes: 1-D interpolation
        axis_c, axis_v, line = (xc, xx, grid[0]) if len(yc) == 1 else (yc, yy, grid[:, 0])
        k = min(3, len(axis_c) - 1)
        vals = interpolate.make_interp_spline(axis_c, line, k=k)(axis_v)
        out = np.broadcast_to(vals[None, :] if len(yc) == 1 else vals[:, None], shape).copy()
    else:
        spline = interpolate.RectBivariateSpline(yc, xc, grid, kx=min(3, len(yc) - 1), ky=min(3, len(xc) - 1))
        out = spline(yy, xx)
    return np.clip(out, grid.min(), grid.max())


def estimate_background(image: Image, cfg: dict) -> Background:
    c = cfg["background"]
    est = ESTIMATORS[c["method"]]
    if c["method"] == "sigma_clip":
        est = lambda v: sigma_clipped_estimate(v, c["sigma_clip"], c["max_iters"])  # noqa: E731
    box = c["box_size"] or max(image.shape)  # null: one global estimate for the whole image
    loc, scale = box_statistics(image.data, box, est)
    background = interpolate_grid(loc, image.shape, c["filter_size"])
    noise = _positive(interpolate_grid(scale, image.shape, c["filter_size"]))
    detection_noise = None
    smooth = cfg.get("persistence", {}).get("smooth_sigma")
    if smooth:
        nan = ~np.isfinite(image.data)
        smoothed = ndimage.gaussian_filter(np.where(nan, np.nanmedian(image.data), image.data), float(smooth))
        smoothed[nan] = np.nan
        _, sscale = box_statistics(smoothed, box, est)
        detection_noise = _positive(interpolate_grid(sscale, image.shape, c["filter_size"]))
    return Background(background, noise, c["method"], detection_noise)


def _positive(noise):
    """The noise must stay strictly positive (it is divided by)."""
    floor = np.nanmax(noise) * 1e-6 if np.isfinite(noise).any() and np.nanmax(noise) > 0 else 1e-12
    return np.where(np.isfinite(noise), np.maximum(noise, floor), floor)
