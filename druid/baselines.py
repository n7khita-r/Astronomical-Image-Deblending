"""Comparison source finders for the radio experiment (paper Sec. 5.1).

Each returns (labels, catalogue DataFrame, residual or None):
  labels     int array like ours (0 = background, otherwise a source/island id)
  catalogue  DataFrame with at least id, x, y, flux (zero-based pixel x, y)
  residual   the method's own model-subtracted image if it has one (PyBDSF:
             image - Gaussian model, as in the paper), else None, in which
             case the caller masks the labelled pixels instead.

Results are cached in results/baseline_cache/ (PyBDSF with wavelets took ~1 h per source in
the paper), keyed on the input file and the parameters.

Installing:
  PyBDSF    pip install bdsf  (binary wheels exist for Linux; otherwise needs
            gfortran + boost to build)
  ProFound  R, then in R: install.packages("ProFound"). Called through
            Rscript with raw binary I/O, so no extra R or Python packages.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Paper Appendix B2 / B3 settings.
PYBDSF_PARAMS = dict(psf_snrcut=5.0, psf_snrcutstack=10.0, blank_limit=None, thresh="hard",
                     thresh_isl=5.0, thresh_pix=3.0, rms_map=True, rms_box=(70, 70))
PROFOUND_PARAMS = dict(skycut=5, rotstats=True, boundstats=True, nearstats=True, groupstats=True,
                       roughpedestal=True, tolerance=15, cliptol=100, expandsigma=2, smooth=True, sigma=1)
# Paper Sec. 4.2 (KiDS injection test): "detection_limit = 2 sigma = skycut,
# area_limit = 3 = pixcut"; everything else at ProFound's defaults. The
# published paper's Appendix A2 gives the full call (reltol=-10, cliptol=100,
# expandsigma=2, expand=1, roughpedestal=TRUE, tolerance=15, deblend=TRUE,
# smooth=TRUE, sigma=1, groupby='segim'); our committed results were run
# without those, which likely explains part of the ProFound difference at mag 25.
PROFOUND_OPTICAL_PARAMS = dict(skycut=2)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _cache_key(fits_path, params) -> str:
    p = Path(fits_path)
    stamp = f"{p.resolve()}|{p.stat().st_size}|{p.stat().st_mtime_ns}|{json.dumps(params, sort_keys=True, default=str)}"
    return hashlib.sha1(stamp.encode()).hexdigest()[:12]


def _cache_dir() -> Path:
    """One fixed folder shared by all runs (each run writes its outputs to a
    new timestamped folder, so the cache cannot live there)."""
    from druid.data import ROOT

    return ROOT / "results" / "baseline_cache"


def _load_cache(out_dir: Path, key: str):
    f = _cache_dir() / f"{key}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    residual = z["residual"] if z["has_residual"] else None
    return z["labels"], pd.read_csv(_cache_dir() / f"{key}.csv"), residual


def _save_cache(out_dir: Path, key: str, labels, cat, residual):
    _cache_dir().mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_cache_dir() / f"{key}.npz", labels=labels, has_residual=residual is not None,
                        residual=residual if residual is not None else np.zeros(0))
    cat.to_csv(_cache_dir() / f"{key}.csv", index=False)


def _need_file(fits_path):
    if fits_path is None or not Path(fits_path).exists():
        raise NotImplementedError("needs the image as a FITS file on disk (real data only)")


# --------------------------------------------------------------------------- #
# PyBDSF
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _numpy_cross_2d():
    """PyBDSF 1.14 calls numpy.cross on 2-D vectors (inside functions that
    import numpy locally), which NumPy >= 2.5 rejects. While PyBDSF runs,
    numpy.cross accepts 2-D vectors again and returns the z component, as
    NumPy < 2 did. Restored afterwards."""
    original = np.cross

    def cross(a, b, *args, **kw):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape[-1:] == (2,) and b.shape[-1:] == (2,):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return original(a, b, *args, **kw)

    np.cross = cross
    try:
        yield
    finally:
        np.cross = original


def _header_frequency(fits_path):
    from astropy.io import fits

    h = fits.getheader(fits_path)
    for key in ("FREQ", "RESTFRQ", "RESTFREQ", "CRVAL3", "CRVAL4"):
        if key == "CRVAL3" and "FREQ" not in str(h.get("CTYPE3", "")).upper():
            continue
        if key == "CRVAL4" and "FREQ" not in str(h.get("CTYPE4", "")).upper():
            continue
        if key in h:
            return float(h[key])
    return None


def run_pybdsf(fits_path, out_dir, wavelets=True, **overrides):
    """bdsf.process_image with the paper's B2 settings (atrous_do = wavelets).
    labels = PyBDSF islands (it fits Gaussians, it does not segment);
    catalogue = its source list; residual = image - Gaussian model."""
    _need_file(fits_path)
    import bdsf  # ImportError -> caller reports "skipped"

    params = {**PYBDSF_PARAMS, "atrous_do": bool(wavelets), **overrides}
    out_dir = Path(out_dir)
    key = _cache_key(fits_path, params)
    cached = _load_cache(out_dir, key)
    if cached is not None:
        return cached

    out_dir.mkdir(parents=True, exist_ok=True)
    if "frequency" not in params and _header_frequency(fits_path) is None:
        # PyBDSF refuses headers without a frequency; it does not affect the
        # single-channel detection/fitting, so any value works.
        params["frequency"] = 1.4e9
    if "beam" not in params:
        # Pass the restoring beam explicitly, as the paper does (B2). PyBDSF's
        # own search of old AIPS HISTORY cards fails on some files (3C452).
        # Added after the cache key: it is derived from the file, which the
        # key already covers.
        from astropy.io import fits

        from druid.data import _header_beam

        restoring = _header_beam(fits.getheader(fits_path))
        if restoring:
            params["beam"] = restoring
    with _numpy_cross_2d():
        img = bdsf.process_image(str(fits_path), quiet=True, **params)
    # PyBDSF arrays are indexed [x, y]; transpose to our [y, x].
    ch0 = np.asarray(img.ch0_arr).T
    labels = np.asarray(img.pyrank).T.astype(int) + 1  # pyrank: -1 background, else island index
    model = np.asarray(img.model_gaus_arr).T if getattr(img, "model_gaus_arr", None) is not None else np.zeros_like(ch0)
    residual = ch0 - model

    from druid.data import read_fits

    wcs = read_fits(fits_path).wcs  # PyBDSF only keeps sky positions for sources
    rows = []
    for src in img.sources:
        x, y = wcs.world_to_pixel_values(*src.posn_sky_centroid[:2])
        px, py = wcs.world_to_pixel_values(*src.posn_sky_max[:2])
        rows.append({"id": src.source_id + 1, "x": float(x), "y": float(y), "peak_x": float(px),
                     "peak_y": float(py), "ra": src.posn_sky_centroid[0], "dec": src.posn_sky_centroid[1],
                     "flux": src.total_flux,
                     "flux_err": src.total_fluxE, "peak": src.peak_flux_max, "island": src.island_id + 1,
                     "n_gaussians": len(src.gaussians)})
    cat = pd.DataFrame(rows, columns=["id", "x", "y", "peak_x", "peak_y", "ra", "dec", "flux", "flux_err", "peak", "island",
                                     "n_gaussians"])
    try:
        img.write_catalog(outfile=str(out_dir / "pybdsf_gaul.fits"), format="fits", catalog_type="gaul", clobber=True)
    except Exception:  # an image with no sources has nothing to write
        pass
    _save_cache(out_dir, key, labels, cat, residual)
    return labels, cat, residual


# --------------------------------------------------------------------------- #
# ProFound (R, through Rscript)
# --------------------------------------------------------------------------- #
_R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
nx <- as.integer(args[2]); ny <- as.integer(args[3])
suppressMessages(library(ProFound))
img <- matrix(readBin(args[1], "double", n = nx * ny, size = 8), nrow = nx, ncol = ny)
img[is.nan(img)] <- NA
params <- jsonlite::fromJSON(args[4])
res <- do.call(profoundProFound, c(list(image = img, magzero = 0, plot = FALSE, verbose = FALSE), params))
con <- file(args[5], "wb"); writeBin(as.integer(res$segim), con, size = 4); close(con)
write.csv(res$segstats, args[6], row.names = FALSE)
"""


def _profound_params(preset="radio", pixcut=3, **overrides):
    base = {"radio": PROFOUND_PARAMS, "optical": PROFOUND_OPTICAL_PARAMS}[preset]
    return {**base, "pixcut": pixcut, **overrides}


def _profound_array(data, params):
    """Run ProFound on a 2-D array through Rscript; returns (labels, catalogue).

    The image goes to R as raw float64 (C order (y, x) == R column-major
    (x, y), ProFound's orientation); segim comes back as raw int32 the same way.
    Peak positions are taken from the image itself (brightest pixel of each
    ProFound segment), so they do not depend on ProFound's pixel-coordinate
    convention; the centroid uses ProFound's xcen/ycen, whose pixel centres
    are at 0.5, 1.5, ... (ours at 0, 1, ...)."""
    from scipy import ndimage

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise ImportError("Rscript not found: install R and ProFound (see README)")
    data = np.asarray(data, dtype=float)
    ny, nx = data.shape
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run.R").write_text(_R_SCRIPT)
        np.ascontiguousarray(data, dtype="<f8").tofile(tmp / "image.bin")
        cmd = [rscript, str(tmp / "run.R"), str(tmp / "image.bin"), str(nx), str(ny),
               json.dumps(params), str(tmp / "segim.bin"), str(tmp / "segstats.csv")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "unknown error"
            if "there is no package" in proc.stderr:
                raise ImportError(f"R package missing ({msg}); see README for installing ProFound")
            raise RuntimeError(f"ProFound failed: {msg}")
        labels = np.fromfile(tmp / "segim.bin", dtype="<i4").reshape(ny, nx).astype(int)
        stats = pd.read_csv(tmp / "segstats.csv")

    ids = stats["segID"].to_numpy(int)
    present = np.isin(ids, np.unique(labels[labels > 0]))
    stats, ids = stats[present].reset_index(drop=True), ids[present]
    finite = np.where(np.isfinite(data), data, -np.inf)
    peaks = np.array(ndimage.maximum_position(finite, labels, ids), dtype=float).reshape(-1, 2)
    cat = pd.DataFrame({"id": ids, "x": stats["xcen"] - 0.5, "y": stats["ycen"] - 0.5,
                        "peak_x": peaks[:, 1], "peak_y": peaks[:, 0],
                        "flux": stats["flux"], "area": stats["N100"]})
    if "flux_err" in stats:
        cat["flux_err"] = stats["flux_err"]
    return labels, cat


def run_profound(fits_path, out_dir, pixcut=3, preset="radio", cache=True, **overrides):
    """ProFound::profoundProFound on a FITS file with the paper's settings:
    preset "radio" (Appendix B3, the 3CR comparison) or "optical" (Sec. 4.2,
    the KiDS injection test). Cached like PyBDSF."""
    _need_file(fits_path)
    from druid.data import read_fits

    params = _profound_params(preset, pixcut, **overrides)
    out_dir = Path(out_dir)
    key = _cache_key(fits_path, params)
    cached = _load_cache(out_dir, key) if cache else None
    if cached is not None:
        return cached
    labels, cat = _profound_array(read_fits(fits_path).data, params)
    if cache:
        _save_cache(out_dir, key, labels, cat, None)
    return labels, cat, None


def profound_on_image(image, out_dir=None, preset="optical", pixcut=3, **overrides):
    """ProFound on an in-memory Image (e.g. a cutout with injected stars), with
    a 'mag' column from the image's zero point. Not cached: every injected
    image is different. (out_dir is accepted for symmetry and not used.)"""
    from druid.data import flux_to_mag

    labels, cat = _profound_array(image.data, _profound_params(preset, pixcut, **overrides))
    if image.zero_point is not None:
        cat["mag"] = flux_to_mag(cat["flux"], image.zero_point)
    return labels, cat, None
