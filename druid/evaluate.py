"""Comparing results with the truth (done): cross-matching, completeness,
magnitude recovery, residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree


def match(ref_x, ref_y, det_x, det_y, max_sep):
    """One-to-one nearest matching within max_sep (closest pairs first).
    Returns (ref_index, det_index, separation) arrays."""
    ref = np.column_stack([ref_x, ref_y]).astype(float)
    det = np.column_stack([det_x, det_y]).astype(float)
    if len(ref) == 0 or len(det) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    pairs = [(r, d) for r, ds in enumerate(cKDTree(det).query_ball_point(ref, max_sep)) for d in ds]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ri, di = np.array(pairs).T
    sep = np.hypot(*(ref[ri] - det[di]).T)
    used_r, used_d, keep = set(), set(), []
    for k in np.argsort(sep):
        if ri[k] not in used_r and di[k] not in used_d:
            used_r.add(ri[k])
            used_d.add(di[k])
            keep.append(k)
    keep = np.array(keep, int)
    return ri[keep], di[keep], sep[keep]


def match_catalogues(truth: pd.DataFrame, detected: pd.DataFrame, max_sep: float, on_peaks=True):
    """Match on detected peak positions (as the paper does) or centroids."""
    dx, dy = ("peak_x", "peak_y") if on_peaks else ("x", "y")
    return match(truth["x"], truth["y"], detected[dx], detected[dy], max_sep)


def score_injection(truth: pd.DataFrame, detected: pd.DataFrame, max_sep: float) -> pd.DataFrame:
    """One row per injected star: its input mag, whether a detection's peak
    lies within max_sep, and the matched detection's measured mag. Used for
    every method (DRUID, ProFound) so they are scored identically."""
    stars = pd.DataFrame({"mag": truth["mag"].to_numpy(dtype=float), "recovered": False, "measured_mag": np.nan})
    if detected is None or len(detected) == 0:
        return stars
    ri, di, _ = match_catalogues(truth, detected, max_sep)
    stars.loc[ri, "recovered"] = True
    if "mag" in detected:
        stars.loc[ri, "measured_mag"] = detected["mag"].to_numpy(dtype=float)[di]
    return stars


def completeness(mags, matched, bin_width=0.5) -> pd.DataFrame:
    """Fraction of true sources recovered per magnitude bin."""
    mags = np.asarray(mags, float)
    edges = np.arange(np.floor(np.nanmin(mags) / bin_width) * bin_width,
                      np.nanmax(mags) + bin_width, bin_width)
    n_all, _ = np.histogram(mags, edges)
    n_hit, _ = np.histogram(mags[np.asarray(matched, bool)], edges)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_all > 0, n_hit / n_all, np.nan)
    return pd.DataFrame({"mag_lo": edges[:-1], "mag_hi": edges[1:], "n": n_all,
                         "recovered": n_hit, "completeness": frac})


def magnitude_difference(true_mag, measured_mag, bin_width=0.5) -> pd.DataFrame:
    """Median and 16/84th percentile of (measured - true) per magnitude bin."""
    true_mag, diff = np.asarray(true_mag, float), np.asarray(measured_mag, float) - np.asarray(true_mag, float)
    ok = np.isfinite(diff)
    if not ok.any():
        return pd.DataFrame(columns=["mag_lo", "mag_hi", "n", "median", "p16", "p84"])
    edges = np.arange(np.floor(true_mag[ok].min() / bin_width) * bin_width,
                      true_mag[ok].max() + bin_width, bin_width)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        d = diff[ok & (true_mag >= lo) & (true_mag < hi)]
        if len(d):
            p16, p50, p84 = np.percentile(d, [16, 50, 84])
            rows.append({"mag_lo": lo, "mag_hi": hi, "n": len(d), "median": p50, "p16": p16, "p84": p84})
    return pd.DataFrame(rows)


def residual(data, labels, background=None):
    """Background-subtracted image with all source pixels set to NaN."""
    res = np.array(data, float) - (background if background is not None else 0)
    res[labels > 0] = np.nan
    return res


def residual_stats(res, noise_sigma=None) -> dict:
    v = res[np.isfinite(res)]
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
           "skew": float(stats.skew(v)), "kurtosis": float(stats.kurtosis(v)), "max": float(v.max())}
    if noise_sigma:
        out["frac_above_3sigma"] = float(np.mean(v > 3 * noise_sigma))
    return out
