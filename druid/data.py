"""Where images come from: synthetic test scenes, source injection, and real
FITS data (KiDS cutout, 3CR radio maps, any file). Everything here is done.

Arrays are indexed [y, x]. Catalogues use zero-based pixel x, y.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Basic types
# --------------------------------------------------------------------------- #
@dataclass
class Beam:
    """Elliptical Gaussian PSF/beam in pixels. PA in degrees, counter-clockwise
    from the +y axis (PA=0: major axis along y)."""

    major: float
    minor: float
    pa: float = 0.0

    @classmethod
    def circular(cls, fwhm: float) -> "Beam":
        return cls(fwhm, fwhm, 0.0)

    @property
    def area(self) -> float:
        """Integral of a unit-peak Gaussian with this FWHM (pixels^2)."""
        return float(np.pi * self.major * self.minor / (4 * np.log(2)))


@dataclass
class Image:
    data: np.ndarray
    name: str = "image"
    wcs: object | None = None  # astropy WCS, None for synthetic data
    beam: Beam | None = None
    pixel_scale: float | None = None  # arcsec / pixel
    zero_point: float | None = None  # AB magnitude zero point
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)

    @property
    def shape(self):
        return self.data.shape


@dataclass
class Sample:
    """An image plus optional ground truth.

    truth keys (synthetic / injected data): background, noise (arrays),
    labels (true segmentation), catalogue (DataFrame), n_peaks, n_islands, peaks_yx.
    """

    image: Image
    truth: dict | None = None

    @property
    def name(self) -> str:
        return self.image.name


def mag_to_flux(mag, zero_point):
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=float) - zero_point))


def flux_to_mag(flux, zero_point):
    flux = np.asarray(flux, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(flux > 0, zero_point - 2.5 * np.log10(flux), np.nan)


# --------------------------------------------------------------------------- #
# Gaussian sources
# --------------------------------------------------------------------------- #
FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))


def gaussian_profile(dy, dx, beam: Beam):
    """Unit-peak elliptical Gaussian at offsets (dy, dx)."""
    t = np.deg2rad(beam.pa)
    u = -dx * np.sin(t) + dy * np.cos(t)  # along major axis
    v = dx * np.cos(t) + dy * np.sin(t)
    return np.exp(-0.5 * ((u / (beam.major * FWHM_TO_SIGMA)) ** 2 + (v / (beam.minor * FWHM_TO_SIGMA)) ** 2))


def gaussian_kernel(beam: Beam, size: int | None = None):
    """Odd-sized kernel normalised to sum 1."""
    half = size // 2 if size else int(np.ceil(4 * max(beam.major, beam.minor) * FWHM_TO_SIGMA))
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    k = gaussian_profile(dy, dx, beam)
    return k / k.sum()


def render_source(shape, x, y, flux, beam: Beam, n_sigma: float = 5.0):
    """Stamp of a source with total `flux` at sub-pixel (x, y).
    Returns (stamp, slices) so you can do image[slices] += stamp."""
    half = int(np.ceil(n_sigma * max(beam.major, beam.minor) * FWHM_TO_SIGMA))
    y0, x0 = int(round(y)) - half, int(round(x)) - half
    dy, dx = np.mgrid[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1].astype(float)
    prof = gaussian_profile(dy - y, dx - x, beam)
    prof *= flux / prof.sum()
    cy0, cy1 = max(y0, 0), min(y0 + 2 * half + 1, shape[0])
    cx0, cx1 = max(x0, 0), min(x0 + 2 * half + 1, shape[1])
    if cy0 >= cy1 or cx0 >= cx1:
        return np.zeros((0, 0)), (slice(0, 0), slice(0, 0))
    return prof[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0], (slice(cy0, cy1), slice(cx0, cx1))


def truth_labels(shape, xs, ys, fluxes, beam, threshold):
    """Each pixel goes to the source contributing most flux there (if > threshold)."""
    best = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    for i, (x, y, f) in enumerate(zip(xs, ys, fluxes), start=1):
        stamp, sl = render_source(shape, x, y, f, beam)
        if stamp.size:
            win = (stamp > best[sl]) & (stamp > threshold)
            best[sl] = np.where(win, stamp, best[sl])
            labels[sl] = np.where(win, i, labels[sl])
    return labels


# --------------------------------------------------------------------------- #
# Synthetic scenes (known answers for testing every stage)
# --------------------------------------------------------------------------- #
SCENES = ("single", "separated", "pair", "nested", "field", "gradient")  # + "blank"
SYNTH_ZERO_POINT = 30.0


def _scene(name: str, seed: int):
    """(shape, sources, background gradient). Source = (x, y, flux, beam, parent index)."""
    psf = Beam.circular(4.0)
    rng = np.random.default_rng(seed)
    if name == "single":  # one source
        return (64, 64), [(32.3, 31.6, 2000.0, psf, None)], (0, 0)
    if name == "separated":  # two islands
        return (64, 96), [(24, 32, 2000.0, psf, None), (72, 30, 1200.0, psf, None)], (0, 0)
    if name == "pair":  # one island, two peaks
        return (64, 64), [(28.8, 32, 2400.0, psf, None), (35.2, 32.5, 1200.0, psf, None)], (0, 0)
    if name == "nested":  # broad source with two compact sub-peaks
        return (96, 96), [(48, 48, 20000.0, Beam(22, 14, 30), None),
                          (40, 44, 900.0, psf, 0), (57, 53, 600.0, psf, 0)], (0, 0)
    if name == "blank":  # noise only, base image for injection
        return (256, 256), [], (0, 0)
    if name in ("field", "gradient"):  # 30 random point sources
        xs, ys = rng.uniform(8, 119, 30), rng.uniform(8, 119, 30)
        fl = 10 ** rng.uniform(2, 3.5, 30)
        grad = (0.05, -0.03) if name == "gradient" else (0, 0)
        return (128, 128), [(x, y, f, psf, None) for x, y, f in zip(xs, ys, fl)], grad
    raise KeyError(f"unknown scene {name!r}; options: {SCENES + ('blank',)}")


def make_scene(name: str, seed: int = 0, noise: float = 1.0, background: float = 100.0) -> Sample:
    shape, sources, (gy, gx) = _scene(name, seed)
    per_source = np.zeros((len(sources),) + shape)
    for i, (x, y, f, beam, _) in enumerate(sources):
        stamp, sl = render_source(shape, x, y, f, beam, n_sigma=6)
        per_source[i][sl] += stamp
    model = per_source.sum(axis=0)

    yy, xx = np.indices(shape)
    bg = background + gy * (yy - shape[0] / 2) + gx * (xx - shape[1] / 2)
    rng = np.random.default_rng(seed + 1)
    image = Image(bg + model + rng.normal(0, noise, shape), name=f"synthetic_{name}",
                  beam=Beam.circular(4.0), zero_point=SYNTH_ZERO_POINT)

    labels = np.zeros(shape, dtype=int)
    if sources:
        labels = np.where(model > 2 * noise, per_source.argmax(axis=0) + 1, 0)
    islands, n_islands = ndimage.label(model > 2 * noise, structure=np.ones((3, 3)))
    peaks = np.argwhere((model == ndimage.maximum_filter(model, 3)) & (model > 5 * noise))
    catalogue = pd.DataFrame([
        {"id": i + 1, "x": x, "y": y, "flux": f, "peak": per_source[i].max(),
         "mag": float(flux_to_mag(f, SYNTH_ZERO_POINT)), "parent_id": None if p is None else p + 1}
        for i, (x, y, f, _, p) in enumerate(sources)
    ], columns=["id", "x", "y", "flux", "peak", "mag", "parent_id"])
    truth = {"background": bg, "noise": np.full(shape, noise), "labels": labels,
             "catalogue": catalogue, "model": model, "n_islands": int(n_islands),
             "n_peaks": len(peaks), "peaks_yx": [tuple(map(int, p)) for p in peaks]}
    return Sample(image, truth)


def inject_sources(sample: Sample, n: int, mag_min: float, mag_max: float, seed: int = 0,
                   margin: int = 10) -> Sample:
    """Add n point sources (uniform positions, magnitudes sampled from the base
    image's catalogue if it has one, else uniform) and return a sample whose
    truth describes the injected sources."""
    img = sample.image
    if img.beam is None or img.zero_point is None:
        raise ValueError("injection needs image.beam and image.zero_point")
    rng = np.random.default_rng(seed)
    base_cat = (sample.truth or {}).get("catalogue")
    if base_cat is not None and len(base_cat) and base_cat["mag"].notna().any():
        pool = base_cat["mag"].dropna().to_numpy()
        pool = pool[(pool >= mag_min) & (pool <= mag_max)]
        mags = rng.choice(pool, n) if len(pool) else rng.uniform(mag_min, mag_max, n)
    else:
        mags = rng.uniform(mag_min, mag_max, n)
    xs = rng.uniform(margin, img.shape[1] - 1 - margin, n)
    ys = rng.uniform(margin, img.shape[0] - 1 - margin, n)
    fluxes = mag_to_flux(mags, img.zero_point)

    data = img.data.copy()
    for x, y, f in zip(xs, ys, fluxes):
        stamp, sl = render_source(data.shape, x, y, f, img.beam)
        data[sl] += stamp
    noise = (sample.truth or {}).get("noise")
    sigma = float(np.median(noise)) if noise is not None else float(np.std(img.data))
    truth = {
        "catalogue": pd.DataFrame({"id": np.arange(1, n + 1), "x": xs, "y": ys, "mag": mags,
                                   "flux": fluxes, "peak": fluxes / img.beam.area}),
        "labels": truth_labels(data.shape, xs, ys, fluxes, img.beam, 2 * sigma),
    }
    for key in ("background", "noise"):
        if sample.truth and key in sample.truth:
            truth[key] = sample.truth[key]
    out = Image(data, f"{img.name}_injected", img.wcs, img.beam, img.pixel_scale, img.zero_point,
                dict(img.meta))
    return Sample(out, truth)


# --------------------------------------------------------------------------- #
# Real data (FITS)
# --------------------------------------------------------------------------- #
def read_fits(path, hdu: int = 0, cutout_size: int | None = None, center_xy=None,
              center_radec=None, zero_point=None, zero_point_key=None,
              psf_fwhm_arcsec=None) -> Image:
    """Read a 2-D FITS image (or only a cutout of it, without loading the rest).
    Picks up WCS, pixel scale, radio beam (BMAJ/BMIN/BPA) and zero point."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    path = resolve(path)
    with fits.open(path, memmap=True) as hdul:
        h = hdul[hdu]
        header = h.header.copy()
        wcs = WCS(header).celestial
        shape = (h.shape[-2], h.shape[-1])
        if cutout_size:
            if center_radec is not None:
                center_xy = wcs.world_to_pixel_values(*center_radec)
            cx, cy = center_xy if center_xy is not None else (shape[1] / 2, shape[0] / 2)
            x0 = max(int(round(cx - cutout_size / 2)), 0)
            y0 = max(int(round(cy - cutout_size / 2)), 0)
            x1, y1 = min(x0 + cutout_size, shape[1]), min(y0 + cutout_size, shape[0])
        else:
            x0, y0, x1, y1 = 0, 0, shape[1], shape[0]
        rows = available_rows(path, hdu)
        if y1 > rows:
            raise ValueError(f"{path.name} is incomplete: only rows 0-{rows - 1} are on disk, but the "
                             f"cutout needs rows {y0}-{y1 - 1}. Move the cutout down or re-download the file.")
        lead = (0,) * (h.header["NAXIS"] - 2)  # radio cubes are often (1, 1, ny, nx)
        data = np.array(h.section[lead + (slice(y0, y1), slice(x0, x1))], dtype=float)
    wcs = wcs[y0:y1, x0:x1]

    scale = float(np.mean(np.abs(proj_plane_pixel_scales(wcs))) * 3600) if wcs.has_celestial else None
    beam = None
    restoring = _header_beam(header)  # (BMAJ, BMIN, BPA) in degrees
    if scale and restoring:
        beam = Beam(restoring[0] * 3600 / scale, restoring[1] * 3600 / scale, restoring[2])
    elif scale and psf_fwhm_arcsec:
        beam = Beam.circular(psf_fwhm_arcsec / scale)
    if zero_point is None and zero_point_key and zero_point_key in header:
        zero_point = float(header[zero_point_key])
    return Image(data, path.stem, wcs, beam, scale, zero_point,
                 {"source_file": str(path), "cutout_origin_xy": (x0, y0), "unit": header.get("BUNIT")})


def available_rows(path, hdu: int = 0) -> int:
    """How many image rows are actually in the file. Less than NAXIS2 when
    the download stopped early (FITS stores the image row by row from y = 0)."""
    import os

    from astropy.io import fits

    with fits.open(resolve(path), memmap=True) as hdul:
        h = hdul[hdu]
        ny, nx = h.shape[-2], h.shape[-1]
        start = hdul.fileinfo(hdu)["datLoc"]
        planes = int(np.prod(h.shape[:-2])) if len(h.shape) > 2 else 1
    if planes != 1:
        return ny
    row_bytes = nx * abs(h.header["BITPIX"]) // 8
    return int(min(ny, max(0, os.path.getsize(resolve(path)) - start) // row_bytes))


def _header_beam(header):
    """Restoring beam (BMAJ, BMIN, BPA), degrees. Old AIPS images (e.g. the
    Atlas of DRAGNs maps) have no BMAJ keyword and only record the beam in a
    HISTORY line like 'AIPS CLEAN BMAJ= 9.7E-05 BMIN= 9.7E-05 BPA= 0.00';
    the last such line wins."""
    import re

    if "BMAJ" in header and "BMIN" in header:
        return float(header["BMAJ"]), float(header["BMIN"]), float(header.get("BPA", 0.0))
    pattern = re.compile(r"BMAJ=\s*([-+.\dEe]+)\s+BMIN=\s*([-+.\dEe]+)\s+BPA=\s*([-+.\dEe]+)")
    found = None
    for line in header.get("HISTORY", []):
        m = pattern.search(str(line))
        if m:
            found = tuple(float(v) for v in m.groups())
    return found


def read_catalogue(path, columns: dict, image: Image, hdu: int = 1) -> pd.DataFrame:
    """Survey catalogue (FITS table) -> DataFrame with our column names
    (columns maps ours -> theirs), restricted to the image footprint, with x, y."""
    from astropy.table import Table

    t = Table.read(resolve(path), hdu=hdu)
    # FITS tables are big-endian; pandas cannot index those, so convert to native order.
    native = lambda a: a.astype(a.dtype.newbyteorder("="))  # noqa: E731
    df = pd.DataFrame({ours: native(np.asarray(t[theirs])) for ours, theirs in columns.items()})
    x, y = image.wcs.world_to_pixel_values(df["ra"].to_numpy(), df["dec"].to_numpy())
    df["x"], df["y"] = x, y
    inside = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
    df = df[inside].reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


def resolve(path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_dataset(spec: str, cfg: dict) -> list[Sample]:
    """'synthetic', 'synthetic:pair,nested', 'kids', 'dragns', 'dragns:3C401',
    or a path to a .fits/.npy file or folder."""
    name, _, arg = spec.partition(":")
    opts = cfg.get("datasets", {}).get(name, {})
    if name == "synthetic":
        scenes = arg.split(",") if arg else SCENES
        return [make_scene(s, opts.get("seed", 0)) for s in scenes]
    if name == "kids":
        img = read_fits(opts["image"], cutout_size=opts.get("cutout_size"), center_xy=opts.get("cutout_center_xy"),
                        center_radec=opts.get("cutout_center_radec"), zero_point=opts.get("zero_point"),
                        zero_point_key=opts.get("zero_point_key"), psf_fwhm_arcsec=opts.get("psf_fwhm_arcsec"))
        truth = None
        if opts.get("catalogue"):
            truth = {"catalogue": read_catalogue(opts["catalogue"], opts["catalogue_columns"], img)}
        return [Sample(img, truth)]
    if name == "dragns":
        folder = resolve(opts.get("directory", "data/dragns"))
        sources = arg.split(",") if arg else opts.get("sources", [])
        missing = [s for s in sources if not (folder / f"{s}.fits").exists()]
        if missing:
            raise FileNotFoundError(f"missing {missing} in {folder} (see README, Data)")
        return [Sample(read_fits(folder / f"{s}.fits")) for s in sources]
    p = resolve(spec)
    files = sorted(p.iterdir()) if p.is_dir() else [p]
    out = []
    for f in files:
        if f.suffix.lower() in (".fits", ".fit"):
            out.append(Sample(read_fits(f)))
        elif f.suffix == ".npy":
            out.append(Sample(Image(np.load(f), f.stem)))
    if not out:
        raise FileNotFoundError(f"no dataset or image files found for {spec!r}")
    return out
