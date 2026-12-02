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


# --------------------------------------------------------------------------- #
# 4. Stage-by-stage checks on hand-built images with exact answers
# --------------------------------------------------------------------------- #
def _exact_cfg(base, **changes):
    """Noise-free settings for the hand-built images: sigma = 1 everywhere,
    detection 2, analysis 1, no lifetime cuts, no smoothing, min area 1."""
    import copy

    c = copy.deepcopy(base)
    c["persistence"].update(detection_threshold=2.0, analysis_threshold=1.0, lifetime_limit=0.0,
                            lifetime_limit_fraction=None, smooth_sigma=None)
    c["components"].update(min_area=1, first_destruction_correction="all")
    for key, value in changes.items():
        section, name = key.split("__")
        c[section][name] = value
    return c


def _exact_run(data, cfg):
    from druid.background import Background
    from druid.components import build_components
    from druid.data import Image
    from druid.persistence import persistence_diagram

    img = Image(np.asarray(data, float))
    bg = Background(np.zeros(img.shape), np.ones(img.shape), "exact")
    diagram = persistence_diagram(img, bg, cfg)
    return diagram, build_components(img.data, diagram, cfg)


def _two_peaks():
    """One row: peak A = 10 (col 1), peak B = 7 (col 17), joined by a
    ridge at 4. B is born at 7 and dies at 4; A never dies (floor 1)."""
    a = np.zeros((5, 21))
    a[2, 1:18] = [10, 8] + [4] * 13 + [6, 7]
    return a


def _chain():
    """Three nested peaks on one row: A = 10, B = 8, C = 6. C merges into B
    at 5.5, B merges into A at 5."""
    a = np.zeros((5, 12))
    a[2, 1:9] = [10, 9, 5, 5, 8, 7, 5.5, 6]
    return a


def _summary(comps):
    """{peak col: (birth, death, area, parent peak col or None, class, cfd)}"""
    col = {c.id: c.peak_yx[1] for c in comps.values()}
    return sorted((c.peak_yx[1], c.birth, c.death, c.area, col.get(c.parent), c.cls, c.from_first_destruction)
                  for c in comps.values())


def structure_checks(cfg):
    rows = []
    g = "stages"

    # persistence pairs and reconstructed regions, exact values
    d, comps = _exact_run(_two_peaks(), _exact_cfg(cfg))
    pairs = sorted((float(b), float(x)) for b, x in zip(d.birth.round(3), d.death.round(3)))
    rows.append(_row(g, "two peaks: (birth, death) pairs", str(pairs), "[(7, 4), (10, 1)]",
                     pairs == [(7.0, 4.0), (10.0, 1.0)]))
    got = _summary(comps)
    want = [(1, 10.0, 1.0, 17, None, 4, False),   # A: whole island above 1, root
            (1, 10.0, 4.0, 2, 1, 1, True),        # CFD of A: cut where it first absorbs B
            (17, 7.0, 4.0, 2, 1, 2, False)]       # B: its region just before merging
    rows.append(_row(g, "two peaks: regions, areas, parents, classes 4/1/2 (Algorithm 1)",
                     str([r[:6] for r in got]), str([r[:6] for r in want]), got == want))

    d, comps = _exact_run(_chain(), _exact_cfg(cfg))
    got = _summary(comps)
    want = [(1, 10.0, 1.0, 8, None, 4, False),    # A root
            (1, 10.0, 5.0, 2, 1, 1, True),        # CFD of A at B's death
            (5, 8.0, 5.0, 4, 1, 3, False),        # B: parent A, has child C -> class 3
            (5, 8.0, 5.5, 2, 5, 1, True),         # CFD of B at C's death
            (8, 6.0, 5.5, 1, 5, 2, False)]        # C: inside B
    rows.append(_row(g, "nested chain: births/deaths, areas, parents, classes 4/1/3/1/2",
                     str([r[:6] for r in got]), str([r[:6] for r in want]), got == want))
    rows.append(_row(g, "nested chain: hierarchy consistent", str(len(check_hierarchy(comps, _chain().shape))),
                     "0 problems", not check_hierarchy(comps, _chain().shape)))
    d, comps = _exact_run(_chain(), _exact_cfg(cfg, components__first_destruction_correction="brightest"))
    n_cfd = sum(c.from_first_destruction for c in comps.values())
    rows.append(_row(g, "CFD 'brightest' (paper): only the island root is corrected", f"{n_cfd} CFD component(s)",
                     "1", n_cfd == 1))
    d, comps = _exact_run(_chain(), _exact_cfg(cfg, components__first_destruction_correction="none"))
    classes = sorted(c.cls for c in comps.values())
    rows.append(_row(g, "CFD off: classes 4/3/2, no class 1", str(classes), "[2, 3, 4]", classes == [2, 3, 4]))

    # each filter switches the faint peak B (birth 7, death 4) at exactly its threshold
    def n_pairs(**changes):
        return len(_exact_run(_two_peaks(), _exact_cfg(cfg, **changes))[0])

    for label, changes, expected in [
            ("detection threshold 6.9 / 7.0 (B peaks at 7)", ("persistence__detection_threshold", 6.9, 7.0), (2, 1)),
            ("lifetime_limit 2.9 / 3.0 (B lifetime 3)", ("persistence__lifetime_limit", 2.9, 3.0), (2, 1)),
            ("lifetime_limit_fraction 1.7 / 1.8 (B: 7/4 = 1.75)",
             ("persistence__lifetime_limit_fraction", 1.7, 1.8), (2, 1))]:
        key, keep, cut = changes
        got = (n_pairs(**{key: keep}), n_pairs(**{key: cut}))
        rows.append(_row(g, f"{label}: components kept", str(got), str(expected), got == expected))

    d, comps = _exact_run(_two_peaks(), _exact_cfg(cfg, persistence__analysis_threshold=5.0))
    got = sorted((c.peak_yx[1], c.death, c.area, c.cls) for c in comps.values())
    rows.append(_row(g, "analysis threshold 5 (above the ridge at 4): island splits into two class-0 sources",
                     str(got), "[(1, 5, 2, 0), (17, 5, 2, 0)]", got == [(1, 5.0, 2, 0), (17, 5.0, 2, 0)]))

    hot = _two_peaks()
    hot[0, 10] = 5.0  # an isolated single-pixel spike
    got = (len(_exact_run(hot, _exact_cfg(cfg))[1]), len(_exact_run(hot, _exact_cfg(cfg, components__min_area=2))[1]))
    rows.append(_row(g, "min_area 1 / 2: single-pixel spike kept / dropped", str(got), "(4, 3)", got == (4, 3)))

    # regions against a brute-force full-image labelling, random smooth images
    from druid.components import CONNECTIVITY

    rng = np.random.default_rng(7)
    mismatches = compared = 0
    for _ in range(10):
        img = ndimage.gaussian_filter(rng.normal(0, 1, (60, 60)), 2) * 20
        d, comps = _exact_run(img, _exact_cfg(cfg))
        for c in comps.values():
            lab, _ = ndimage.label(img > c.death, structure=CONNECTIVITY)
            truth = lab == lab[c.peak_yx]
            compared += 1
            mismatches += int(not np.array_equal(truth, c.full_mask(img.shape)))
    rows.append(_row(g, "component regions vs brute-force labelling of {I > death} (10 random images)",
                     f"{mismatches} mismatches in {compared}", "0", compared > 0 and mismatches == 0))

    # Eq. 5 on an elliptical beam: a mask that misses the wings is corrected exactly
    from druid.data import Image
    from druid.measure import beam_correct, measure

    beam = Beam(6.0, 3.0, 35.0)
    stamp, sl = render_source((64, 64), 32.0, 32.0, 100.0, beam, n_sigma=8)
    data = np.zeros((64, 64))
    data[sl] += stamp
    ok, got = True, []
    for cut in (0.5, 0.2, 0.05):
        labels = (data > cut * data.max()).astype(int)
        cat = beam_correct(measure(Image(data, beam=beam), labels), labels, beam)
        got.append(round(float(cat["flux"].iloc[0]), 2))
        ok &= abs(cat["flux"].iloc[0] - 100.0) < 0.1
    rows.append(_row(g, "Eq. 5, elliptical beam: corrected flux for masks cut at 50/20/5% of peak", str(got),
                     "100 each (true flux)", ok))
    return rows


def validate(cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = library_checks() + background_checks(cfg) + structure_checks(cfg)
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
