"""Validation on synthetic data (proposal: "each stage will first be tested on
small synthetic images whose peaks, merge levels and hierarchy are known in
advance; where a library equivalent exists, our implementation is checked
against it").

  python run.py --experiment validate

Writes validation.md / validation.csv (one row per check, with PASS/FAIL)
and validation_scenes.png (every scene with its segmentation and the true
and detected positions). Takes a few seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from druid import evaluate, paper
from druid.background import estimate_background, mad_estimate, rms_estimate, sigma_clipped_estimate
from druid.components import check_hierarchy
from druid.data import SCENES, Beam, gaussian_kernel, make_scene, render_source
from druid.persistence import compute_persistence
from druid.pipeline import run_pipeline


def _row(group, check, value, expected, ok):
    return {"group": group, "check": check, "ours": value, "expected": expected, "result": "PASS" if ok else "FAIL"}


# --------------------------------------------------------------------------- #
# 1. Building blocks against library equivalents
# --------------------------------------------------------------------------- #
def library_checks():
    rows = []
    rng = np.random.default_rng(0)
    v = rng.normal(10.0, 2.0, 20000)
    v[:400] += 300.0  # 2% bright "source" pixels in the box

    loc, scale = rms_estimate(v)
    rows.append(_row("estimators", "RMS vs numpy mean/std", f"{loc:.4f} / {scale:.4f}",
                     f"{v.mean():.4f} / {v.std():.4f}", np.isclose(loc, v.mean()) and np.isclose(scale, v.std())))
    loc, scale = mad_estimate(v)
    ref = stats.median_abs_deviation(v, scale="normal")
    rows.append(_row("estimators", "MAD vs scipy median_abs_deviation(scale='normal')", f"{scale:.4f}",
                     f"{ref:.4f}", np.isclose(scale, ref, rtol=1e-4) and np.isclose(loc, np.median(v))))
    loc, scale = sigma_clipped_estimate(v, 3.0, 10)
    try:
        from astropy.stats import sigma_clipped_stats

        m, _, s = sigma_clipped_stats(v, sigma=3.0, maxiters=10)
        rows.append(_row("estimators", "sigma-clip vs astropy sigma_clipped_stats (mean / std)",
                         f"{loc:.4f} / {scale:.4f}", f"{m:.4f} / {s:.4f}",
                         np.isclose(loc, m, rtol=1e-3) and np.isclose(scale, s, rtol=0.02)))
    except ImportError:
        rows.append(_row("estimators", "sigma-clip vs astropy", "astropy missing", "-", False))
    rows.append(_row("estimators", "sigma-clip ignores 2% bright pixels (true 10 / 2)",
                     f"{loc:.3f} / {scale:.3f}", "10 / 2", abs(loc - 10) < 0.1 and abs(scale - 2) < 0.1))

    k = gaussian_kernel(Beam.circular(4.0), size=31)
    delta = np.zeros((31, 31))
    delta[15, 15] = 1
    ref = ndimage.gaussian_filter(delta, 4.0 / (2 * np.sqrt(2 * np.log(2))), mode="constant", truncate=10)
    err = np.abs(k - ref / ref.sum()).max()
    rows.append(_row("kernels", "circular Gaussian vs scipy gaussian_filter (max abs diff)", f"{err:.1e}",
                     "< 2e-4", err < 2e-4))
    k0, k90 = gaussian_kernel(Beam(8, 3, 0), size=31), gaussian_kernel(Beam(8, 3, 90), size=31)
    rows.append(_row("kernels", "elliptical beam orientation (PA 0 along y, PA 90 along x)",
                     "ok" if k0[20, 15] > k0[15, 20] and k90[15, 20] > k90[20, 15] else "wrong", "ok",
                     k0[20, 15] > k0[15, 20] and k90[15, 20] > k90[20, 15]))
    stamp, _ = render_source((64, 64), 30.3, 20.7, 500.0, Beam.circular(3))
    rows.append(_row("kernels", "rendered point source keeps its total flux", f"{stamp.sum():.4f}", "500",
                     np.isclose(stamp.sum(), 500)))

    # cripser conventions: two minima joined by a ridge (sublevel filtration)
    a = np.zeros((9, 15))
    a[4, 3], a[4, 11] = -10, -6
    a[4, 4:11] = -2
    try:
        d = compute_persistence(a)
        fin = d.subset(np.isfinite(d.death))
        ok = len(fin) == 1 and fin.birth[0] == -6 and fin.death[0] == -2 and tuple(fin.birth_yx[0]) == (4, 11)
        rows.append(_row("persistence", "cripser: one finite pair, birth -6 at (row 4, col 11), death -2",
                         f"{len(fin)} pair(s): {fin.birth.tolist()} / {fin.death.tolist()} at "
                         f"{[tuple(map(int, p)) for p in fin.birth_yx]}", "1: [-6] / [-2] at (4, 11)", ok))
        b = np.zeros((3, 3))
        b[0, 0], b[1, 1] = -5, -4  # touching only at a corner
        d = compute_persistence(b)
        n_comp = int((d.birth < -3).sum())
        rows.append(_row("persistence", "cripser: diagonal neighbours are separate (4-connectivity)",
                         f"{n_comp} components", "2", n_comp == 2))
    except ImportError as exc:
        rows.append(_row("persistence", "cripser available", str(exc), "installed", False))
    return rows


# --------------------------------------------------------------------------- #
# 2. Background maps against the known background
# --------------------------------------------------------------------------- #
def background_checks(cfg):
    rows = []
    for scene in ("field", "gradient"):
        s = make_scene(scene, cfg["datasets"]["synthetic"].get("seed", 0))
        bg = estimate_background(s.image, cfg)
        err90 = float(np.percentile(np.abs(bg.background - s.truth["background"]), 90))
        noise = float(np.median(bg.noise))
        rows.append(_row("background", f"{scene}: 90th percentile |background error| (noise sigma = 1)",
                         f"{err90:.3f}", "< 1", err90 < 1))
        rows.append(_row("background", f"{scene}: median noise estimate", f"{noise:.3f}", "1 +/- 0.2",
                         abs(noise - 1) < 0.2))
    return rows


# --------------------------------------------------------------------------- #
# 3. Whole pipeline on every scene against the known answer
# --------------------------------------------------------------------------- #
EXPECTED_SOURCES = {"single": 1, "separated": 2, "pair": 2, "nested": 3}


def scene_checks(cfg):
    rows, panels = [], []
    seed = cfg["datasets"]["synthetic"].get("seed", 0)
    radius = cfg["evaluation"]["match_radius"]
    for scene in SCENES:
        s = make_scene(scene, seed)
        state, status = run_pipeline(s, cfg, raise_errors=True)
        comps, cat, truth = state["components"], state["catalogue"], s.truth["catalogue"]
        islands = len({c.island for c in comps.values()})
        problems = check_hierarchy(comps, s.image.shape)
        ri, di, sep = evaluate.match_catalogues(truth, cat, radius)
        panels.append((s, state))
        tag = f"{scene}"
        rows.append(_row("scenes", f"{tag}: hierarchy consistent (parents contain children, links symmetric)",
                         f"{len(problems)} problems", "0", not problems))
        if scene in EXPECTED_SOURCES:
            rows.append(_row("scenes", f"{tag}: islands", str(islands), str(s.truth["n_islands"]),
                             islands == s.truth["n_islands"]))
            rows.append(_row("scenes", f"{tag}: sources found / matched to truth",
                             f"{len(cat)} / {len(ri)}", f"{EXPECTED_SOURCES[scene]} / {EXPECTED_SOURCES[scene]}",
                             len(cat) == EXPECTED_SOURCES[scene] and len(ri) == EXPECTED_SOURCES[scene]))
            if len(ri):
                rows.append(_row("scenes", f"{tag}: max peak position error (px)", f"{sep.max():.2f}", "<= 1.5",
                                 sep.max() <= 1.5))
        else:  # random fields: recall of bright, isolated stars
            x, y = truth["x"].to_numpy(), truth["y"].to_numpy()
            nearest = (np.hypot(x[:, None] - x, y[:, None] - y) + np.eye(len(x)) * 1e9).min(1)
            easy = (truth["peak"].to_numpy() > 10) & (nearest > 2 * s.image.beam.major)
            found = np.zeros(len(truth), bool)
            found[ri] = True
            rec = float(found[easy].mean())
            rows.append(_row("scenes", f"{tag}: recovered bright (>10 sigma) isolated stars",
                             f"{found[easy].sum()}/{easy.sum()} ({rec:.0%})", ">= 90%", rec >= 0.9))
            flux_ratio = cat["flux"].to_numpy()[di][easy[ri]] / truth["flux"].to_numpy()[ri][easy[ri]]
            med = float(np.median(flux_ratio)) if len(flux_ratio) else np.nan
            rows.append(_row("scenes", f"{tag}: median measured / true flux, those stars (Eq. 5 corrected)",
                             f"{med:.3f}", "1 +/- 0.05", abs(med - 1) < 0.05))
    return rows, panels


def plot_scenes(panels, path):
    import matplotlib.pyplot as plt

    from druid.plots import _edges, _save

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4), squeeze=False)
    for ax, (s, state) in zip(axes[0], panels):
        data = s.image.data - s.truth["background"]
        lo, hi = np.percentile(data, [1, 99.7])
        ax.imshow(data, origin="lower", cmap="gray_r", vmin=lo, vmax=hi)
        edge = _edges(state["labels"])
        ax.imshow(np.ma.masked_where(~edge, edge), origin="lower", cmap="cool", interpolation="nearest")
        t, c = s.truth["catalogue"], state["catalogue"]
        ax.scatter(t["x"], t["y"], s=60, facecolors="none", edgecolors="tab:green", lw=1, label="true position")
        ax.scatter(c["peak_x"], c["peak_y"], s=20, marker="x", c="tab:red", lw=1, label="detected peak")
        ax.set_title(s.name.replace("synthetic_", ""), fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].legend(fontsize=7, loc="lower left")
    _save(fig, path)


def validate(cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = library_checks() + background_checks(cfg)
    scene_rows, panels = scene_checks(cfg)
    rows += scene_rows
    plot_scenes(panels, out / "validation_scenes.png")
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False)
    n_fail = int((table["result"] == "FAIL").sum())
    note = f"{len(table) - n_fail} of {len(table)} checks pass." + (f" {n_fail} FAIL." if n_fail else "")
    text = paper.write(table, out, "Validation on synthetic data", note)
    (out / "paper_comparison.md").rename(out / "validation.md")
    (out / "paper_comparison.csv").unlink(missing_ok=True)
    return text.replace("paper_comparison", "validation")
