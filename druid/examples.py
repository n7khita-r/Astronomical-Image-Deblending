"""Example figures for the report (python run.py --experiment examples).

  kids_blends.png         a few blended KiDS sources: zoomed image, our
                          segmentation, their persistence diagram, their
                          component tree
  kids_overview.png       a 500 x 500 px patch of the KiDS cutout with the
                          segmentation and detected peaks
  radio_<source>.png      one 3CR source through the pipeline stage by stage
  synthetic_nested.png    the same for the synthetic nested scene

Real data that is not on disk is skipped with a message.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, PowerNorm  # noqa: E402

from druid.data import load_dataset, make_scene  # noqa: E402
from druid.evaluate import residual  # noqa: E402
from druid.pipeline import load_config, run_pipeline  # noqa: E402

def _save(fig, path):
    """Tight bounding box so titles and colour bars are never cut off."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


CLASS_COLOURS = {0: "0.45", 1: "tab:purple", 2: "tab:blue", 3: "tab:orange", 4: "tab:green"}
CLASS_NAMES = {0: "0 isolated", 1: "1 first destruction", 2: "2 blended peak", 3: "3 intermediate", 4: "4 whole island"}


# --------------------------------------------------------------------------- #
# Panels (each draws into a given axis)
# --------------------------------------------------------------------------- #
def _norm(data):
    v = data[np.isfinite(data)]
    if v.size == 0:
        return PowerNorm(0.5, 0, 1)
    lo, hi = np.percentile(v, [5, 99.8])
    return PowerNorm(0.5, vmin=lo, vmax=hi if hi > lo else lo + 1, clip=True)


def panel_image(ax, data, title, window=None):
    d = data if window is None else data[window]
    ax.imshow(d, origin="lower", cmap="gray_r", norm=_norm(d), interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def panel_segmentation(ax, data, labels, catalogue=None, window=None, title="segmentation"):
    """Image with each source region outlined in its own colour and the detected peaks."""
    y0, x0 = (window[0].start, window[1].start) if window is not None else (0, 0)
    d = data if window is None else data[window]
    lab = labels if window is None else labels[window]
    ax.imshow(d, origin="lower", cmap="gray_r", norm=_norm(d), interpolation="nearest")
    ids = np.unique(lab[lab > 0])
    rng = np.random.default_rng(1)
    palette = plt.get_cmap("tab10")
    colour_of = {i: palette(k % 10) for k, i in enumerate(rng.permutation(ids))}
    for i in ids:  # one thin outline per source region
        ax.contour((lab == i).astype(float), levels=[0.5], colors=[colour_of[i]], linewidths=1.1)
    if catalogue is not None and len(catalogue):
        px, py = catalogue["peak_x"].to_numpy() - x0, catalogue["peak_y"].to_numpy() - y0
        inside = (px >= 0) & (py >= 0) & (px < lab.shape[1]) & (py < lab.shape[0])
        ax.scatter(px[inside], py[inside], marker="+", s=40, c="red", lw=1)
    ax.set_title(f"{title} ({len(ids)} sources in view)", fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def panel_diagram(ax, comps, noise=None, cfg=None):
    """Components' (birth, death), coloured by class; dashed lines = thresholds."""
    b = np.array([c.birth for c in comps])
    d = np.array([c.death for c in comps])
    cls = [c.cls for c in comps]
    for k in sorted(set(cls)):
        sel = np.array(cls) == k
        ax.scatter(b[sel], d[sel], s=28, color=CLASS_COLOURS.get(k, "k"), edgecolor="white", lw=0.6,
                   label=CLASS_NAMES.get(k, str(k)), zorder=3)
    lo, hi = min(d.min(), 0), b.max() * 1.05
    ax.plot([lo, hi], [lo, hi], ":", color="0.5", lw=0.8)
    if noise is not None and cfg is not None:
        det = cfg["persistence"]["detection_threshold"] * noise
        ax.axvline(det, color="tab:red", ls="--", lw=0.8, label="detection threshold")
    ax.set_xlabel("birth (peak level)", fontsize=8)
    ax.set_ylabel("death (merge level)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("persistence diagram", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9, edgecolor="none")


def panel_tree(ax, comps_all, ids):
    """Component tree: each component is a bar from its death to its birth
    level, joined to its parent at its death level; colour = class."""
    sub = {k: comps_all[k] for k in ids}
    order = []

    def visit(cid):
        order.append(cid)
        for k in sorted(sub[cid].children, key=lambda k: -sub[k].birth if k in sub else 0):
            if k in sub:
                visit(k)

    for c in sorted((c for c in sub.values() if c.parent not in sub), key=lambda c: -c.birth):
        visit(c.id)
    pos = {k: i for i, k in enumerate(order)}
    for k in order:
        c = sub[k]
        ax.plot([pos[k]] * 2, [c.death, c.birth], color=CLASS_COLOURS.get(c.cls, "k"), lw=3,
                solid_capstyle="butt")
        if c.parent in pos:
            ax.plot([pos[k], pos[c.parent]], [c.death] * 2, color="0.6", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{k}\n(cl {sub[k].cls})" for k in order], fontsize=6)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("intensity", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("component tree", fontsize=9)


def panel_residual(ax, res, title="residual / noise", lim=5):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.85")
    im = ax.imshow(res, origin="lower", cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
    return im


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _square_window(bbox, shape, pad=8, min_size=24):
    y0, y1, x0, x1 = bbox
    size = max(y1 - y0, x1 - x0, min_size) + 2 * pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ys = int(np.clip(cy - size // 2, 0, max(shape[0] - size, 0)))
    xs = int(np.clip(cx - size // 2, 0, max(shape[1] - size, 0)))
    return np.s_[ys:ys + size, xs:xs + size]


def pick_blends(state, n=3, min_size=12, max_size=120):
    """Islands holding 2+ sources, of a size that shows well when zoomed.
    Prefers islands with more sources, then brighter ones."""
    comps, labels = state["components"], state["labels"]
    sources_in = {}
    for sid in np.unique(labels[labels > 0]):
        if sid in comps:
            sources_in.setdefault(comps[sid].island, []).append(sid)
    cands = []
    for island, srcs in sources_in.items():
        root = comps.get(island)
        if root is None or root.bbox is None or len(srcs) < 2:
            continue
        h, w = root.bbox[1] - root.bbox[0], root.bbox[3] - root.bbox[2]
        if min_size <= max(h, w) <= max_size:
            cands.append((min(len(srcs), 4), root.birth, island))
    cands.sort(reverse=True)
    return [c[2] for c in cands[:n]]


def blends_figure(sample, cfg, path, n=3, state=None):
    state = state or run_pipeline(sample, cfg, raise_errors=True)[0]
    data = sample.image.data - state["background"].background
    islands = pick_blends(state, n)
    if not islands:
        print("  examples: no blended islands found")
        return None
    comps = state["components"]
    fig, axes = plt.subplots(len(islands), 4, figsize=(13, 3.3 * len(islands)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1.15, 1.15]})
    for r, island in enumerate(islands):
        win = _square_window(comps[island].bbox, data.shape)
        ids = [k for k, c in comps.items() if c.island == island]
        panel_image(axes[r, 0], data, f"island {island}: image", win)
        panel_segmentation(axes[r, 1], data, state["labels"], state["catalogue"], win, "DRUID")
        noise = float(np.median(state["background"].threshold_noise[win]))
        panel_diagram(axes[r, 2], [comps[k] for k in ids], noise, cfg)
        panel_tree(axes[r, 3], comps, ids)
    _save(fig, path)
    return path


def overview_figure(sample, cfg, path, size=500, state=None):
    state = state or run_pipeline(sample, cfg, raise_errors=True)[0]
    data = sample.image.data - state["background"].background
    ny, nx = data.shape
    s = min(size, ny, nx)
    win = np.s_[(ny - s) // 2:(ny - s) // 2 + s, (nx - s) // 2:(nx - s) // 2 + s]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    panel_image(axes[0], data, f"{sample.name}: central {s} x {s} px", win)
    panel_segmentation(axes[1], data, state["labels"], state["catalogue"], win, "DRUID segmentation")
    _save(fig, path)
    return path


def stages_figure(sample, cfg, path, state=None):
    """One image through the pipeline: input, noise map, persistence diagram,
    component tree, segmentation, residual."""
    state = state or run_pipeline(sample, cfg, raise_errors=True)[0]
    bg = state["background"]
    data = sample.image.data - bg.background
    comps = state["components"]
    fig, axes = plt.subplots(1, 6, figsize=(20, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.2, 1.3, 1, 1]})
    panel_image(axes[0], data, "1. background-subtracted image")
    im = axes[1].imshow(bg.threshold_noise, origin="lower", cmap="viridis")
    axes[1].set_title("2. noise map (detection)", fontsize=9)
    axes[1].set_xticks([]), axes[1].set_yticks([])
    fig.colorbar(im, ax=axes[1], fraction=0.046).ax.tick_params(labelsize=6)
    panel_diagram(axes[2], list(comps.values()), float(np.median(bg.threshold_noise)), cfg)
    axes[2].set_title("3. persistence diagram", fontsize=9)
    biggest = max({c.island for c in comps.values()},
                  key=lambda i: sum(1 for c in comps.values() if c.island == i))
    panel_tree(axes[3], comps, [k for k, c in comps.items() if c.island == biggest])
    axes[3].set_title(f"4. component tree (island {biggest})", fontsize=9)
    panel_segmentation(axes[4], data, state["labels"], state["catalogue"], title="5. segmentation")
    im = panel_residual(axes[5], residual(sample.image.data, state["labels"], bg.background) / bg.noise,
                        "6. residual / noise")
    fig.colorbar(im, ax=axes[5], fraction=0.046).ax.tick_params(labelsize=6)
    fig.suptitle(sample.name, fontsize=11)
    _save(fig, path)
    return path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def examples(out, overrides=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    cfg = load_config("synthetic", list(overrides) + ["output.png=false"])
    made.append(stages_figure(make_scene("nested"), cfg, out / "synthetic_nested.png"))

    try:
        cfg = load_config("kids", list(overrides) + ["output.png=false"])
        sample = load_dataset("kids", cfg)[0]
        state = run_pipeline(sample, cfg, raise_errors=True)[0]
        made.append(blends_figure(sample, cfg, out / "kids_blends.png", state=state))
        made.append(overview_figure(sample, cfg, out / "kids_overview.png", state=state))
    except (FileNotFoundError, ImportError, KeyError) as exc:
        print(f"  KiDS examples skipped: {exc}")

    try:
        cfg = load_config("dragns", list(overrides) + ["output.png=false"])
        for sample in load_dataset("dragns", cfg):
            made.append(stages_figure(sample, cfg, out / f"radio_{sample.name}.png"))
    except (FileNotFoundError, ImportError, KeyError) as exc:
        print(f"  radio examples skipped: {exc}")
    return [p for p in made if p is not None]
