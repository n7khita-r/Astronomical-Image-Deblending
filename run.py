"""Run the pipeline (or an experiment) and save every step under results/.

  python run.py                                    # all synthetic test scenes
  python run.py --dataset synthetic:pair --until components
  python run.py --seed background                  # use the true background (synthetic only)
  python run.py --dataset kids                     # real data, see README
  python run.py --set persistence.lifetime_limit=2

  python run.py --experiment simulation            # inject sources, measure completeness
  python run.py --experiment radio --dataset dragns
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from druid import evaluate, plots
from druid.baselines import run_profound, run_pybdsf
from druid.data import ROOT, inject_sources, load_dataset
from druid.pipeline import STAGE_NAMES, load_config, run_pipeline, status_table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=None, help="synthetic, synthetic:pair,nested, kids, dragns, dragns:3C401, or a file")
    p.add_argument("--experiment", choices=["simulation", "radio"])
    p.add_argument("--until", choices=STAGE_NAMES, help="stop after this stage")
    p.add_argument("--seed", nargs="+", default=[], choices=["background", "segmentation"],
                   help="take these stages from ground truth instead of running them")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--no-png", action="store_true")
    args = p.parse_args()

    default = {"simulation": "synthetic:blank", "radio": "dragns"}.get(args.experiment, "synthetic")
    dataset = args.dataset or default
    cfg = load_config(dataset, args.overrides + (["output.png=false"] if args.no_png else []))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / cfg["output"]["dir"] / f"{stamp}_{args.experiment or dataset.replace(':', '_')}"
    samples = load_dataset(dataset, cfg)

    if args.experiment == "simulation":
        simulation(samples[0], cfg, out, args.seed)
    elif args.experiment == "radio":
        radio(samples, cfg, out, args.seed)
    else:
        results = {}
        for s in samples:
            state, status = run_pipeline(s, cfg, out, args.until, args.seed)
            results[s.name] = status
            for stage, note in state["notes"].items():
                print(f"  {s.name} / {stage}: {note}")
        print("\n" + status_table(results))
    print(f"\nOutputs saved in {out}")


def simulation(base, cfg, out, seed):
    """Paper experiment 1: inject point sources, run, compare with what was injected."""
    sim = cfg["simulation"]
    sample = inject_sources(base, sim["n_sources"], sim["mag_min"], sim["mag_max"], sim["seed"])
    state, status = run_pipeline(sample, cfg, out, seed=seed)
    print(status_table({sample.name: status}))
    if "catalogue" not in state:
        print("\nNo catalogue yet (some stages are TODO). Try --seed segmentation.")
        return
    truth, det = sample.truth["catalogue"], state["catalogue"]
    ri, di, _ = evaluate.match_catalogues(truth, det, cfg["evaluation"]["match_radius"])
    matched = np.zeros(len(truth), bool)
    matched[ri] = True
    comp = evaluate.completeness(truth["mag"], matched, cfg["evaluation"]["mag_bin_width"])
    true_mag, meas_mag = truth["mag"].to_numpy()[ri], det["mag"].to_numpy()[di]
    diff = evaluate.magnitude_difference(true_mag, meas_mag, cfg["evaluation"]["mag_bin_width"])
    comp.to_csv(out / "completeness.csv", index=False)
    diff.to_csv(out / "magnitude_difference.csv", index=False)
    plots.plot_completeness(comp, out / "completeness.png")
    plots.plot_magnitude_difference(true_mag, meas_mag, diff, out / "magnitude_difference.png")
    plots.plot_detections(sample.image, out / "detections.png", det, truth)
    print(f"\ninjected {len(truth)}, detected {len(det)}, matched {len(ri)}")


def radio(samples, cfg, out, seed):
    """Paper experiment 2: DRUID vs PyBDSF vs ProFound residuals on 3CR sources."""
    summary = {}
    for s in samples:
        state, status = run_pipeline(s, cfg, out, seed=seed)
        print(status_table({s.name: status}))
        labels = {"druid": state["labels"]} if "labels" in state else {}
        for name, fn in (("pybdsf", run_pybdsf), ("profound", run_profound)):
            try:
                labels[name] = fn(s.image.meta.get("source_file"), out / s.name / name)[0]
            except (NotImplementedError, ImportError) as exc:
                print(f"  {name}: skipped ({exc})")
        bg = state.get("background")
        res = {k: evaluate.residual(s.image.data, lab, bg.background if bg else None) for k, lab in labels.items()}
        if res:
            plots.plot_residuals(res, out / s.name / "residuals.png")
        sigma = float(np.median(bg.noise)) if bg else None
        summary[s.name] = {k: evaluate.residual_stats(r, sigma) for k, r in res.items()}
    (out / "residual_stats.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
