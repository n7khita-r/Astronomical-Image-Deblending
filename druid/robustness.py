"""Making the injection test (paper Sec. 4) robust.

The single-cutout test rests on one 2000 x 2000 patch and one random
placement of fake stars. Here we

  robustness   repeat it on a grid of cutouts across the KiDS tile, with
               several seeds each, and pool the results with error bars;
  sensitivity  re-run a few cutouts with one setting changed at a time, to
               show the result does not hinge on one lucky parameter value.

Settings are the ones in config.yaml: the paper's appendix values, plus
sigma-thresholds measured on the smoothed image. That last choice was made by
comparing a single-cutout run with the paper's completeness (see README); the
multi-cutout runs here use it unchanged.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

from druid import evaluate, paper
from druid.data import available_rows, inject_sources, load_dataset, resolve
from druid.pipeline import run_pipeline

MAG25 = (24.75, 25.25)
MAG245 = (24.25, 24.75)


# --------------------------------------------------------------------------- #
# Cutout positions
# --------------------------------------------------------------------------- #
def cutout_grid(cfg, n: int, border: int = 1000):
    """n x n cutout centres (tile pixels) spread over the usable tile: inside
    the paper's 1000 px border and below the last row on disk."""
    from astropy.io import fits

    opts = cfg["datasets"]["kids"]
    path, size = resolve(opts["image"]), opts["cutout_size"]
    with fits.open(path, memmap=True) as h:
        ny, nx = h[0].shape
    on_disk = available_rows(path)  # < ny only if the download stopped early
    top = min(ny - border, on_disk)
    lo_x, hi_x = border + size / 2, nx - border - size / 2
    lo_y, hi_y = border + size / 2, top - size / 2
    xs = np.linspace(lo_x, hi_x, n) if n > 1 else [nx / 2]
    ys = np.linspace(lo_y, hi_y, n) if n > 1 else [min(ny / 2, hi_y)]
    return [(int(round(x)), int(round(y))) for y in ys for x in xs], (nx, ny, on_disk, border, size)


def load_cutout(cfg, center_xy):
    c = copy.deepcopy(cfg)
    c["datasets"]["kids"]["cutout_center_xy"] = list(center_xy)
    c["datasets"]["kids"]["cutout_center_radec"] = None
    return load_dataset("kids", c)[0]


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def one_run(base, cfg, seed, profound_dir=None):
    """Inject, run, match. Returns a dict of summary numbers, the per-star
    table (input mag, recovered?, measured mag) for DRUID, and the same table
    for ProFound on the same injected image (None unless profound_dir is
    given). ProFound errors propagate so the caller can decide to stop using it."""
    sim = cfg["simulation"]
    sample = inject_sources(base, sim["n_sources"], sim["mag_min"], sim["mag_max"], seed)
    state, status = run_pipeline(sample, cfg, raise_errors=True)
    truth, det = sample.truth["catalogue"], state["catalogue"]
    radius = cfg["evaluation"]["match_radius"]
    stars = evaluate.score_injection(truth, det, radius)
    summary = summarise(stars) | {"n_detected": len(det)}
    pf_stars = None
    if profound_dir is not None:
        from druid.baselines import profound_on_image

        _, pf_cat, _ = profound_on_image(sample.image, profound_dir, preset="optical", pixcut=sim["profound_pixcut"])
        pf_stars = evaluate.score_injection(truth, pf_cat, radius)
        summary |= {f"profound_{k}": v for k, v in summarise(pf_stars).items()} | {"profound_n_detected": len(pf_cat)}
    return summary, stars, pf_stars


def _window(stars, lo, hi):
    sel = (stars["mag"] >= lo) & (stars["mag"] < hi)
    return (float(stars.loc[sel, "recovered"].mean()) if sel.any() else np.nan), int(sel.sum())


def summarise(stars) -> dict:
    c25, n25 = _window(stars, *MAG25)
    c245, n245 = _window(stars, *MAG245)
    rec = stars[stars["recovered"]]
    d = rec["measured_mag"] - rec["mag"]
    return {"completeness_25": c25, "n_25": n25, "completeness_24.5": c245, "n_24.5": n245,
            "completeness_all": float(stars["recovered"].mean()), "n_injected": len(stars),
            "dmag_bright": float(np.nanmedian(d[rec["mag"] < 23])) if (rec["mag"] < 23).any() else np.nan,
            "dmag_faint": float(np.nanmedian(d[rec["mag"] >= 24.5])) if (rec["mag"] >= 24.5).any() else np.nan}


# --------------------------------------------------------------------------- #
# Pooling with error bars
# --------------------------------------------------------------------------- #
def pooled_completeness(all_stars: list, bin_width=0.5, n_boot=1000, rng=0) -> pd.DataFrame:
    """Completeness per magnitude bin, pooled over runs, with a bootstrap over
    runs (resample whole runs, so cutout-to-cutout differences count)."""
    rng = np.random.default_rng(rng)
    mags = np.concatenate([s["mag"].to_numpy() for s in all_stars])
    edges = np.arange(np.floor(mags.min() / bin_width) * bin_width, mags.max() + bin_width, bin_width)
    # per run: counts per bin
    n = np.array([np.histogram(s["mag"], edges)[0] for s in all_stars])
    k = np.array([np.histogram(s.loc[s["recovered"], "mag"], edges)[0] for s in all_stars])
    pooled = k.sum(0) / np.maximum(n.sum(0), 1)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(all_stars), len(all_stars))
        boots.append(k[pick].sum(0) / np.maximum(n[pick].sum(0), 1))
    lo, hi = np.percentile(boots, [16, 84], axis=0)
    import warnings

    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins with no run having >= 5 stars
        per_run = np.where(n >= 5, k / np.maximum(n, 1), np.nan)
        run_std = np.nanstd(per_run, axis=0)
    return pd.DataFrame({"mag_lo": edges[:-1], "mag_hi": edges[1:], "n": n.sum(0), "recovered": k.sum(0),
                         "completeness": np.where(n.sum(0) > 0, pooled, np.nan), "p16": lo, "p84": hi,
                         "run_std": run_std})


def bootstrap_window(all_stars: list, lo, hi, n_boot=1000, rng=0):
    """Pooled completeness in [lo, hi) with a 16-84% bootstrap interval over runs."""
    rng = np.random.default_rng(rng)
    k = np.array([((s["mag"] >= lo) & (s["mag"] < hi) & s["recovered"]).sum() for s in all_stars])
    n = np.array([((s["mag"] >= lo) & (s["mag"] < hi)).sum() for s in all_stars])
    boots = [k[p].sum() / max(n[p].sum(), 1) for p in (rng.integers(0, len(n), len(n)) for _ in range(n_boot))]
    return k.sum() / max(n.sum(), 1), *np.percentile(boots, [16, 84]), int(n.sum())


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def robustness(cfg, out, grid=3, seeds=3):
    from druid import plots

    out.mkdir(parents=True, exist_ok=True)
    centres, tile = cutout_grid(cfg, grid)
    rows, all_stars, pf_all = [], [], []
    use_pf = bool(cfg["simulation"].get("compare_profound"))
    t0 = time.time()
    for ci, centre in enumerate(centres):
        base = load_cutout(cfg, centre)
        for seed in range(seeds):
            try:
                summary, stars, pf_stars = one_run(base, cfg, seed, out / "profound_tmp" if use_pf else None)
            except (ImportError, NotImplementedError, RuntimeError) as exc:  # R / ProFound not usable
                print(f"  ProFound: skipped from now on ({type(exc).__name__}: {exc})")
                use_pf = False
                summary, stars, pf_stars = one_run(base, cfg, seed)
            stars["cutout"], stars["seed"] = ci, seed
            all_stars.append(stars)
            if pf_stars is not None:
                pf_stars["cutout"], pf_stars["seed"] = ci, seed
                pf_all.append(pf_stars)
            rows.append({"cutout": ci, "x": centre[0], "y": centre[1], "seed": seed,
                         "n_kids_sources": len(base.truth["catalogue"]), **summary})
            pf_msg = f", ProFound {summary['profound_completeness_25']:.0%}" if pf_stars is not None else ""
            print(f"  cutout {ci + 1}/{len(centres)} at {centre}, seed {seed}: "
                  f"completeness at 25 = {summary['completeness_25']:.0%} (n={summary['n_25']}){pf_msg}, "
                  f"{time.time() - t0:.0f}s")
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    width = cfg["evaluation"]["mag_bin_width"]
    pd.concat([s.assign(method="DRUID") for s in all_stars] +
              [s.assign(method="ProFound") for s in pf_all]).to_csv(out / "injected_stars.csv", index=False)
    table = pooled_completeness(all_stars, width)
    table.to_csv(out / "completeness_pooled.csv", index=False)
    pf_table = pooled_completeness(pf_all, width) if pf_all else None
    if pf_table is not None:
        pf_table.to_csv(out / "completeness_pooled_profound.csv", index=False)

    c25 = bootstrap_window(all_stars, *MAG25)
    c245 = bootstrap_window(all_stars, *MAG245)
    per_cutout = runs.groupby("cutout")["completeness_25"].mean()
    plots.plot_completeness_band(table, out / "completeness_pooled.png",
                                 runs=[pooled_completeness([s], width) for s in _by_cutout(all_stars)],
                                 reference=(25.0, paper.SIMULATION["druid_completeness_mag25"]),
                                 others={"ProFound": pf_table} if pf_table is not None else None,
                                 references={"ProFound": (25.0, paper.SIMULATION["profound_completeness_mag25"])}
                                 if pf_table is not None else None)
    plots.plot_cutout_layout(tile, centres, per_cutout.to_numpy(), out / "cutouts.png")

    fmt = lambda c: f"{c[0]:.0%} [{c[1]:.0%}, {c[2]:.0%}] (n={c[3]})"  # noqa: E731
    rows_out = [
        ("all", "runs", f"{len(centres)} cutouts x {seeds} seeds = {len(runs)}", "1 tile"),
        ("all", "injected stars", f"{int(runs['n_injected'].sum())}", "55 000"),
        ("DRUID", "completeness at mag 25 (pooled, 16-84% bootstrap over runs)", fmt(c25), "83%"),
        ("DRUID", "completeness at mag 25, spread between cutouts (min-max of cutout means)",
         f"{per_cutout.min():.0%} - {per_cutout.max():.0%}", "-"),
        ("DRUID", "completeness at mag 24.5 (pooled)", fmt(c245), "-"),
        ("DRUID", "median measured - input mag, input < 23 (median over runs)",
         f"{runs['dmag_bright'].median():+.3f}", "tight linear relation (Fig. 5)"),
        ("DRUID", "median measured - input mag, input >= 24.5 (median over runs)",
         f"{runs['dmag_faint'].median():+.3f}", "negative: faint sources measured too bright (Fig. 7)"),
    ]
    if pf_all:
        p25, p245 = bootstrap_window(pf_all, *MAG25), bootstrap_window(pf_all, *MAG245)
        pf_cut = runs.groupby("cutout")["profound_completeness_25"].mean()
        rows_out += [
            ("ProFound", "completeness at mag 25 (pooled, 16-84% bootstrap over runs)", fmt(p25), "28%"),
            ("ProFound", "completeness at mag 25, spread between cutouts (min-max of cutout means)",
             f"{pf_cut.min():.0%} - {pf_cut.max():.0%}", "-"),
            ("ProFound", "completeness at mag 24.5 (pooled)", fmt(p245), "90%"),
            ("ProFound", "median measured - input mag, input < 23 (median over runs)",
             f"{runs['profound_dmag_bright'].median():+.3f}", "-"),
            ("ProFound", "median measured - input mag, input >= 24.5 (median over runs)",
             f"{runs['profound_dmag_faint'].median():+.3f}", "-"),
        ]
    comp = pd.DataFrame(rows_out, columns=["method", "quantity", "ours", "paper"])
    return paper.write(comp, out, "Injection test over many cutouts: ours vs DRUID paper Sec. 4.3")


def _by_cutout(all_stars):
    df = pd.concat(all_stars)
    return [g for _, g in df.groupby("cutout")]


SENSITIVITY = [
    ("baseline (config.yaml)", []),
    ("lifetime_limit_fraction 1.5", ["persistence.lifetime_limit_fraction=1.5"]),
    ("lifetime_limit_fraction 2.5", ["persistence.lifetime_limit_fraction=2.5"]),
    ("smooth_sigma 1.0", ["persistence.smooth_sigma=1.0"]),
    ("smooth_sigma 2.0", ["persistence.smooth_sigma=2.0"]),
    ("detection_threshold 2.5", ["persistence.detection_threshold=2.5"]),
    ("min_area 5", ["components.min_area=5"]),
    ("match_radius 2.0 px", ["evaluation.match_radius=2.0"]),
    ("match_radius 3.0 px", ["evaluation.match_radius=3.0"]),
    ("first_destruction_correction brightest", ["components.first_destruction_correction=brightest"]),
]


def sensitivity(cfg, out, grid=3, seeds=1):
    """One setting changed at a time, on the diagonal cutouts of the grid."""
    out.mkdir(parents=True, exist_ok=True)
    centres, _ = cutout_grid(cfg, grid)
    centres = centres[::grid + 1] if grid > 1 else centres  # the diagonal: 3 of 9 for a 3x3 grid
    bases = [load_cutout(cfg, c) for c in centres]
    rows = []
    for name, overrides in SENSITIVITY:
        c = with_overrides(cfg, overrides)
        stars = []
        for base in bases:
            for seed in range(seeds):
                _, s, _ = one_run(base, c, seed)
                stars.append(s)
        c25, lo, hi, n25 = bootstrap_window(stars, *MAG25)
        allstars = pd.concat(stars)
        s = summarise(allstars)
        rows.append({"setting": name, "completeness_25": round(c25, 3), "p16": round(lo, 3), "p84": round(hi, 3),
                     "n_25": n25, "completeness_24.5": round(s["completeness_24.5"], 3),
                     "completeness_all": round(s["completeness_all"], 3),
                     "dmag_faint": round(s["dmag_faint"], 3)})
        print(f"  {name:40s} completeness at 25 = {c25:.0%} [{lo:.0%}, {hi:.0%}]")
    table = pd.DataFrame(rows)
    table.to_csv(out / "sensitivity.csv", index=False)
    return paper.write(table, out, "Sensitivity of the injection test to one setting at a time",
                       f"{len(centres)} cutouts x {seeds} seed(s) per setting. Paper: 83% at mag 25.")


def with_overrides(cfg, overrides):
    """Copy of cfg with 'section.key=value' changes applied (same syntax as --set)."""
    import yaml

    c = copy.deepcopy(cfg)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = c
        for part in parents:
            node = node[part]
        if last not in node:
            raise KeyError(f"unknown config key {key!r}")
        node[last] = yaml.safe_load(value)
    return c


# --------------------------------------------------------------------------- #
# False detections and cutout-level error bars
# --------------------------------------------------------------------------- #
FALSEPOS_SETTINGS = [
    ("baseline (config.yaml)", []),
    ("lifetime_limit_fraction 1.5", ["persistence.lifetime_limit_fraction=1.5"]),
    ("lifetime_limit_fraction 2.5", ["persistence.lifetime_limit_fraction=2.5"]),
    ("smooth_sigma 1.0", ["persistence.smooth_sigma=1.0"]),
    ("smooth_sigma 2.0", ["persistence.smooth_sigma=2.0"]),
]


def _inverted(sample):
    """The cutout multiplied by -1. Real sources are all positive, so every
    source found in the inverted image is a noise peak or artefact: a false
    detection. Same noise, same size, same background structure."""
    from druid.data import Image, Sample

    img = sample.image
    return Sample(Image(-img.data, f"{img.name}_inverted", img.wcs, img.beam, img.pixel_scale,
                        img.zero_point, dict(img.meta)), None)


def false_detections(cfg, out, grid=3, seeds=None):
    """Detections on each cutout and on its inverted copy, for the baseline
    and the settings that moved completeness most in the sensitivity sweep.
    False-detection rate = detections in the inverted image / detections in
    the real one (pooled over cutouts)."""
    out.mkdir(parents=True, exist_ok=True)
    centres, tile = cutout_grid(cfg, grid)
    bases = [load_cutout(cfg, c) for c in centres]
    area_arcmin2 = sum(b.image.data.size for b in bases) * (bases[0].image.pixel_scale / 60) ** 2
    rows, per_cutout = [], []
    for name, overrides in FALSEPOS_SETTINGS:
        c = with_overrides(cfg, overrides)
        n_real = n_false = 0
        for ci, base in enumerate(bases):
            real = len(run_pipeline(base, c, raise_errors=True)[0]["catalogue"])
            false = len(run_pipeline(_inverted(base), c, raise_errors=True)[0]["catalogue"])
            n_real, n_false = n_real + real, n_false + false
            per_cutout.append({"setting": name, "cutout": ci, "x": centres[ci][0], "y": centres[ci][1],
                               "detections": real, "false_detections": false})
        rows.append({"setting": name, "detections": n_real, "false_detections": n_false,
                     "false_rate": round(n_false / max(n_real, 1), 4),
                     "false_per_arcmin2": round(n_false / area_arcmin2, 3)})
        print(f"  {name:32s} detections {n_real:6d}  false {n_false:5d}  ({n_false / max(n_real, 1):.1%})")
    pd.DataFrame(per_cutout).to_csv(out / "false_detections_per_cutout.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "false_detections.csv", index=False)
    return paper.write(table, out, "False detections: DRUID on the inverted image",
                       f"{len(bases)} cutouts of 2000x2000 px ({area_arcmin2:.0f} arcmin^2 in total). Every "
                       "detection in the inverted image is false, since real sources are positive. "
                       "The paper does not report false detections.")


def cutout_bootstrap(stars: pd.DataFrame, lo, hi, n_boot=5000, rng=0):
    """Pooled completeness in [lo, hi) with 16-84% and 2.5-97.5% intervals
    from resampling whole cutouts. Seeds within a cutout share the same sky
    (bright stars, crowding), so they are not independent; resampling runs
    would make the interval too narrow."""
    rng = np.random.default_rng(rng)
    d = stars[(stars["mag"] >= lo) & (stars["mag"] < hi)]
    g = d.groupby("cutout")["recovered"].agg(["sum", "count"]).to_numpy()
    boots = [g[i, 0].sum() / g[i, 1].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(n_boot))]
    per_cutout = d.groupby("cutout")["recovered"].mean()
    return {"completeness": d["recovered"].mean(), "p16": np.percentile(boots, 16), "p84": np.percentile(boots, 84),
            "p2.5": np.percentile(boots, 2.5), "p97.5": np.percentile(boots, 97.5), "n": len(d),
            "cutout_min": per_cutout.min(), "cutout_median": per_cutout.median(), "cutout_max": per_cutout.max()}


def errorbars(out, results_dir=None):
    """Cutout-level error bars for the latest robustness run's injected stars."""
    from druid.data import ROOT

    folder = results_dir or sorted((ROOT / "results").glob("*_robustness"))[-1]
    stars = pd.read_csv(folder / "injected_stars.csv")
    if "method" not in stars:
        stars["method"] = "DRUID"
    rows = []
    for method, s in stars.groupby("method"):
        for label, (lo, hi) in (("mag 25 (24.75-25.25)", MAG25), ("mag 24.5 (24.25-24.75)", MAG245)):
            b = cutout_bootstrap(s, lo, hi)
            rows.append({"method": method, "window": label, "completeness": f"{b['completeness']:.1%}",
                         "16-84% (cutouts)": f"[{b['p16']:.1%}, {b['p84']:.1%}]",
                         "95% (cutouts)": f"[{b['p2.5']:.1%}, {b['p97.5']:.1%}]",
                         "cutouts min / median / max": f"{b['cutout_min']:.0%} / {b['cutout_median']:.0%} / "
                                                       f"{b['cutout_max']:.0%}", "n stars": b["n"]})
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "errorbars.csv", index=False)
    return paper.write(table, out, f"Completeness with cutout-level bootstrap ({folder.name})",
                       "Resamples the 9 cutouts (not the 27 runs): seeds in one cutout share its sky, so they "
                       "are not independent. Paper: DRUID 83% at mag 25; ProFound 28% at 25, 90% at 24.5.")
