"""Runs the stages in order, saves each stage's output, and records a status
per stage instead of crashing on unfinished (TODO) work.

Statuses: ok | seeded (taken from ground truth) | TODO | blocked (an earlier
stage has no output) | missing package | FAILED (a real bug).
"""

from __future__ import annotations

import copy
import json
import traceback
from pathlib import Path

import numpy as np
import yaml

from druid import NotYetImplemented
from druid.background import Background, estimate_background
from druid.components import build_components
from druid.data import ROOT, Sample, flux_to_mag
from druid.measure import beam_correct, measure
from druid.persistence import persistence_diagram, prepared_data
from druid.segmentation import segment
from druid import plots


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(dataset: str = "synthetic", overrides=(), path=ROOT / "config.yaml") -> dict:
    """config.yaml + the dataset's `overrides` section + command-line
    overrides like 'persistence.lifetime_limit=2'."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    name = dataset.partition(":")[0]
    _merge(cfg, cfg.get("datasets", {}).get(name, {}).get("overrides", {}))
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        if last not in node and not parents[:1] == ["datasets"]:
            raise KeyError(f"unknown config key {key!r}")
        node[last] = yaml.safe_load(value)
    return cfg


def _merge(base: dict, extra: dict):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)


# --------------------------------------------------------------------------- #
# Stages: (name, needs, function(state, cfg))
# --------------------------------------------------------------------------- #
def _background(s, cfg):
    s["background"] = estimate_background(s["image"], cfg)


def _persistence(s, cfg):
    s["diagram"] = persistence_diagram(s["image"], s["background"], cfg)


def _components(s, cfg):
    data = prepared_data(s["image"], s["background"], cfg["persistence"].get("smooth_sigma"))
    s["components"] = build_components(data, s["diagram"], cfg)


def _segmentation(s, cfg):
    data = prepared_data(s["image"], s["background"], cfg["persistence"].get("smooth_sigma"))
    s["labels"] = segment(s["components"], s["image"].shape, cfg, data)


def _measure(s, cfg):
    s["catalogue"] = measure(s["image"], s["labels"], s.get("background"), s.get("components"))
    if cfg["measure"]["beam_correction"] and s["image"].beam is not None:
        unit = str(s["image"].meta.get("unit") or "").upper()
        s["catalogue"] = beam_correct(s["catalogue"], s["labels"], s["image"].beam, per_beam="BEAM" in unit)
        if s["image"].zero_point is not None:
            s["catalogue"]["mag"] = flux_to_mag(s["catalogue"]["flux"], s["image"].zero_point)


STAGES = [
    ("background", [], _background),
    ("persistence", ["background"], _persistence),
    ("components", ["persistence"], _components),
    ("segmentation", ["components"], _segmentation),
    ("measure", ["segmentation"], _measure),
]
STAGE_NAMES = [name for name, _, _ in STAGES]
SEEDABLE = ("background", "segmentation")


def _seed(name, state, truth) -> bool:
    if name == "background" and "background" in truth and "noise" in truth:
        state["background"] = Background(truth["background"], truth["noise"], "truth")
        return True
    if name == "segmentation" and "labels" in truth:
        state["labels"] = truth["labels"]
        return True
    return False


def run_pipeline(sample: Sample, cfg: dict, out_dir=None, until=None, seed=(), raise_errors=False):
    """Returns (state dict, {stage: status}). `seed` = stages to take from ground truth."""
    for name in list(seed) + ([until] if until else []):
        if name not in STAGE_NAMES:
            raise KeyError(f"unknown stage {name!r}; stages: {STAGE_NAMES}")
    state = {"image": sample.image}
    status, notes = {}, {}
    out = Path(out_dir) / sample.name if out_dir else None
    if out:
        _save("input", state, out, cfg)

    stopped = False
    for name, needs, fn in STAGES:
        if stopped:
            status[name] = ""
            continue
        if name in seed:
            status[name] = "seeded" if _seed(name, state, sample.truth or {}) else "blocked"
            notes[name] = "" if status[name] == "seeded" else "no ground truth to seed from"
        elif any(status.get(n) not in ("ok", "seeded") for n in needs):
            status[name] = "blocked"
        else:
            try:
                fn(state, cfg)
                status[name] = "ok"
            except NotYetImplemented as exc:
                status[name], notes[name] = "TODO", str(exc)
            except ImportError as exc:
                status[name], notes[name] = "missing package", str(exc)
            except Exception as exc:
                if raise_errors:
                    raise
                status[name], notes[name] = "FAILED", f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        if out and status[name] in ("ok", "seeded"):
            _save(name, state, out, cfg)
        stopped = name == until
    state["notes"] = notes
    return state, status


# --------------------------------------------------------------------------- #
# Saving intermediate outputs: <out>/<sample>/<N>_<stage>/
# --------------------------------------------------------------------------- #
def _save(stage, s, out: Path, cfg):
    d = out / (f"{STAGE_NAMES.index(stage) + 1}_{stage}" if stage in STAGE_NAMES else f"0_{stage}")
    d.mkdir(parents=True, exist_ok=True)
    png = cfg["output"]["png"]
    img = s["image"]
    if stage == "input":
        np.save(d / "image.npy", img.data)
        info = {"name": img.name, "shape": list(img.shape), "beam": vars(img.beam) if img.beam else None,
                "pixel_scale_arcsec": img.pixel_scale, "zero_point": img.zero_point}
        (d / "info.json").write_text(json.dumps(info, indent=2, default=float))
        png and plots.plot_image(img, d / "image.png")
    elif stage == "background":
        np.save(d / "background.npy", s["background"].background)
        np.save(d / "noise.npy", s["background"].noise)
        png and plots.plot_background(s["background"], d / "background.png")
    elif stage == "persistence":
        dg = s["diagram"]
        np.savez(d / "diagram.npz", birth=dg.birth, death=dg.death, birth_yx=dg.birth_yx, death_yx=dg.death_yx)
        png and plots.plot_diagram(dg, d / "diagram.png")
    elif stage == "components":
        rows = [{k: getattr(c, k) for k in ("id", "birth", "death", "peak_yx", "parent", "children",
                                            "island", "cls", "area")} for c in s["components"].values()]
        (d / "components.json").write_text(json.dumps(rows, indent=2, default=lambda o: o.tolist()
                                                     if hasattr(o, "tolist") else str(o)))
        png and plots.plot_hierarchy(s["components"], d / "hierarchy.png")
    elif stage == "segmentation":
        np.save(d / "labels.npy", s["labels"])
        png and plots.plot_segmentation(img, s["labels"], d / "segmentation.png")
    elif stage == "measure":
        s["catalogue"].to_csv(d / "catalogue.csv", index=False)
        png and plots.plot_detections(img, d / "detections.png", s["catalogue"])


def status_table(results: dict) -> str:
    """results: {sample name: {stage: status}}"""
    w = max([6] + [len(n) for n in results])
    cols = [max(len(n), 7) for n in STAGE_NAMES]
    lines = ["sample".ljust(w) + " | " + " | ".join(n.ljust(c) for n, c in zip(STAGE_NAMES, cols))]
    lines.append("-" * len(lines[0]))
    for sample, st in results.items():
        lines.append(sample.ljust(w) + " | " + " | ".join(st.get(n, "").ljust(c) for n, c in zip(STAGE_NAMES, cols)))
    return "\n".join(lines)
