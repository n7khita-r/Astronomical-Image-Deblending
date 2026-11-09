"""All figures (done). Every function saves a PNG to `path`."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage  # noqa: E402


def _limits(data):
    v = data[np.isfinite(data)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [1, 99.5])
    return lo, hi if hi > lo else lo + 1


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _show(ax, data, title, cmap="gray"):
    lo, hi = _limits(data)
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title)
    return im


def plot_image(image, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.colorbar(_show(ax, image.data, image.name), ax=ax, fraction=0.046)
    _save(fig, path)


def plot_background(bg, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, arr, title in zip(axes, (bg.background, bg.noise), ("background", "noise (1 sigma)")):
        fig.colorbar(_show(ax, arr, f"{title} [{bg.method}]", "viridis"), ax=ax, fraction=0.046)
    _save(fig, path)


def plot_diagram(diagram, path, title="persistence diagram"):
    fig, ax = plt.subplots(figsize=(5, 5))
    fin = np.isfinite(diagram.death)
    ax.scatter(diagram.birth[fin], diagram.death[fin], s=10, label="finite")
    if (~fin).any():
        y = diagram.death[fin].min() if fin.any() else 0
        ax.scatter(diagram.birth[~fin], np.full((~fin).sum(), y), marker="^", c="r", label="never dies")
    vals = np.concatenate([diagram.birth, diagram.death[fin]]) if len(diagram) else np.array([0, 1])
    ax.plot([vals.min(), vals.max()], [vals.min(), vals.max()], "k--", lw=0.8)
    ax.set(xlabel="birth", ylabel="death", title=f"{title} ({diagram.convention}, n={len(diagram)})")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_hierarchy(components, path):
    """Each component is a bar from death to birth level, joined to its parent."""
    fig, ax = plt.subplots(figsize=(6, 5))
    order = []

    def visit(cid):
        order.append(cid)
        for k in sorted(components[cid].children, key=lambda k: -components[k].birth):
            if k in components:
                visit(k)

    for c in sorted((c for c in components.values() if c.parent is None), key=lambda c: -c.birth):
        visit(c.id)
    order += [k for k in components if k not in order]
    pos = {k: i for i, k in enumerate(order)}
    colours = {0: "gray", 1: "purple", 2: "tab:blue", 3: "tab:orange", 4: "tab:green"}
    for k in order:
        c = components[k]
        ax.plot([pos[k]] * 2, [c.death, c.birth], color=colours.get(c.cls, "k"), lw=2)
        if c.parent in pos:
            ax.plot([pos[k], pos[c.parent]], [c.death] * 2, color="0.6", lw=0.8)
    ax.set(xticks=range(len(order)), xlabel="component", ylabel="intensity",
           title=f"hierarchy (n={len(components)})")
    ax.set_xticklabels(order, fontsize=6, rotation=90)
    _save(fig, path)


def plot_segmentation(image, labels, path, title="segmentation"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    _show(axes[0], image.data, f"{title}: boundaries")
    edge = (labels > 0) & ((ndimage.maximum_filter(labels, 3) != labels) |
                           (ndimage.minimum_filter(labels, 3) != labels))
    axes[0].imshow(np.ma.masked_where(~edge, edge), origin="lower", cmap=ListedColormap(["cyan"]))
    _, inv = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(0)
    colours = rng.uniform(0.2, 1, (inv.max() + 1, 4))
    colours[:, 3], colours[0] = 1, (0, 0, 0, 0)
    axes[1].imshow(inv.reshape(labels.shape), origin="lower", cmap=ListedColormap(colours),
                   interpolation="nearest")
    axes[1].set_title(f"labels (n={len(np.unique(labels)) - (labels == 0).any()})")
    _save(fig, path)


def plot_detections(image, path, detected=None, truth=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    _show(ax, image.data, "detections")
    if truth is not None and len(truth):
        ax.scatter(truth["x"], truth["y"], s=40, facecolors="none", edgecolors="lime",
                   label=f"truth ({len(truth)})")
    if detected is not None and len(detected):
        ax.scatter(detected["x"], detected["y"], s=12, marker="x", c="r",
                   label=f"detected ({len(detected)})")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, path)


def plot_completeness(table, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(0.5 * (table["mag_lo"] + table["mag_hi"]), table["completeness"], "o-")
    ax.set(ylim=(-0.02, 1.05), xlabel="input magnitude", ylabel="completeness")
    _save(fig, path)


def plot_magnitude_difference(true_mag, measured_mag, table, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(true_mag, np.asarray(measured_mag) - np.asarray(true_mag), s=3, alpha=0.4)
    if len(table):
        xc = 0.5 * (table["mag_lo"] + table["mag_hi"])
        ax.errorbar(xc, table["median"], yerr=[table["median"] - table["p16"], table["p84"] - table["median"]],
                    fmt="o-", c="k", ms=3)
    ax.axhline(0, c="0.5", lw=0.8)
    ax.set(xlabel="input magnitude", ylabel="measured - input")
    _save(fig, path)


def plot_completeness_band(table, path, runs=(), reference=None):
    """Pooled completeness with its 16-84% bootstrap band; thin lines are the
    individual cutouts; `reference` = (mag, completeness) from the paper."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in runs:
        ax.plot(0.5 * (r["mag_lo"] + r["mag_hi"]), r["completeness"], c="0.75", lw=0.8)
    x = 0.5 * (table["mag_lo"] + table["mag_hi"])
    ax.fill_between(x, table["p16"], table["p84"], color="tab:blue", alpha=0.25, lw=0)
    ax.plot(x, table["completeness"], "o-", c="tab:blue", ms=3, label="ours, pooled (16-84% band)")
    if runs:
        ax.plot([], [], c="0.75", lw=0.8, label="single cutouts")
    if reference:
        ax.plot(*reference, "*", c="tab:red", ms=12, label="paper (DRUID)")
    ax.set(ylim=(-0.02, 1.05), xlabel="input magnitude", ylabel="completeness")
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def plot_cutout_layout(tile, centres, values, path):
    """Where the cutouts sit on the tile, coloured by their completeness at mag 25."""
    nx, ny, top, border, size = tile
    fig, ax = plt.subplots(figsize=(5, 5.3))
    ax.add_patch(plt.Rectangle((0, 0), nx, ny, fill=False, ec="k"))
    ax.add_patch(plt.Rectangle((border, border), nx - 2 * border, ny - 2 * border, fill=False, ec="0.5", ls="--"))
    if top < ny:
        ax.add_patch(plt.Rectangle((0, top), nx, ny - top, color="0.85", lw=0))
        ax.text(nx / 2, (top + ny) / 2, "not downloaded", ha="center", va="center", fontsize=8)
    cmap = plt.get_cmap("viridis")
    for (cx, cy), v in zip(centres, values):
        ax.add_patch(plt.Rectangle((cx - size / 2, cy - size / 2), size, size, color=cmap(v), alpha=0.8))
        ax.text(cx, cy, f"{v:.0%}", ha="center", va="center", fontsize=8, color="w")
    ax.set(xlim=(-200, nx + 200), ylim=(-200, ny + 200), aspect="equal", xlabel="x (px)", ylabel="y (px)",
           title="cutouts: completeness at mag 25")
    _save(fig, path)


def plot_magnitude_histograms(injected_mag, recovered_true_mag, recovered_measured_mag, path, bin_width=0.25):
    """Paper Fig. 4: magnitudes of the injected sources against those of the
    recovered ones (by input magnitude, and as measured)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    mags = np.concatenate([np.asarray(injected_mag, float), np.asarray(recovered_measured_mag, float)])
    mags = mags[np.isfinite(mags)]
    bins = np.arange(np.floor(mags.min()), np.ceil(mags.max()) + bin_width, bin_width)
    ax.hist(injected_mag, bins=bins, histtype="stepfilled", color="0.85", label=f"injected ({len(injected_mag)})")
    ax.hist(recovered_true_mag, bins=bins, histtype="step", lw=1.5, color="tab:blue",
            label=f"recovered, input mag ({len(recovered_true_mag)})")
    ax.hist(np.asarray(recovered_measured_mag, float)[np.isfinite(recovered_measured_mag)], bins=bins,
            histtype="step", lw=1.5, ls="--", color="tab:orange", label="recovered, measured mag")
    ax.set(xlabel="AB magnitude", ylabel="number of sources")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, path)


def plot_magnitude_difference_snr(snr, true_mag, measured_mag, path):
    """Paper Fig. 7: (measured - input) magnitude against signal-to-noise,
    with the running median."""
    snr, diff = np.asarray(snr, float), np.asarray(measured_mag, float) - np.asarray(true_mag, float)
    ok = np.isfinite(snr) & np.isfinite(diff) & (snr > 0)
    snr, diff = snr[ok], diff[ok]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(snr, diff, s=4, alpha=0.4, color="tab:blue")
    if len(snr) > 10:
        edges = np.logspace(np.log10(snr.min()), np.log10(snr.max()), 15)
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            d = diff[(snr >= lo) & (snr < hi)]
            if len(d) >= 5:
                mid.append(np.sqrt(lo * hi))
                med.append(np.median(d))
        ax.plot(mid, med, "o-", c="k", ms=3, label="running median")
        ax.legend(fontsize=8)
    ax.axhline(0, c="0.5", lw=0.8)
    ax.set(xscale="log", xlabel="SNR (flux / flux error)", ylabel="measured - input magnitude",
           ylim=(np.clip(np.percentile(diff, 1), -3, 0) - 0.1, np.clip(np.percentile(diff, 99), 0, 3) + 0.1)
           if len(diff) else None)
    _save(fig, path)


def plot_residual_distributions(values: dict, path, lim=10.0):
    """Paper Fig. 9: histograms of noise-normalised residuals (pooled over
    images), one line per method, against a unit Gaussian."""
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(-lim, lim, 161)
    for name, v in values.items():
        ax.hist(np.clip(v, -lim, lim), bins=bins, density=True, histtype="step", lw=1.5, label=name)
    x = 0.5 * (bins[1:] + bins[:-1])
    ax.plot(x, np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="N(0, 1)")
    ax.set(yscale="log", ylim=(1e-5, 1), xlabel="residual / local noise", ylabel="density")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_residuals(residuals: dict, path):
    """One column per method: residual image on top, its histogram below."""
    n = len(residuals)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), squeeze=False)
    allv = np.concatenate([r[np.isfinite(r)] for r in residuals.values()])
    lo, hi = _limits(allv)
    for i, (name, r) in enumerate(residuals.items()):
        axes[0, i].imshow(r, origin="lower", cmap="RdBu_r", vmin=lo, vmax=hi)
        axes[0, i].set_title(name)
        axes[1, i].hist(r[np.isfinite(r)], bins=100, range=(lo, hi), density=True, color="0.4")
        axes[1, i].set_yscale("log")
    _save(fig, path)
