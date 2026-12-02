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
import pandas as pd

from druid import evaluate, paper, plots
from druid.baselines import profound_on_image as run_profound_image
from druid.baselines import run_profound, run_pybdsf
from druid.data import ROOT, inject_sources, load_dataset
from druid.pipeline import STAGE_NAMES, load_config, run_pipeline, status_table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=None, help="synthetic, synthetic:pair,nested, kids, dragns, dragns:3C401, or a file")
    p.add_argument("--experiment", choices=["validate", "examples", "simulation", "radio", "robustness", "sensitivity",
                                            "falsepos", "errorbars"],
                   help="validate: checks on synthetic data (druid/validate.py); robustness / sensitivity: "
                        "the KiDS injection test over many cutouts (druid/robustness.py)")
    p.add_argument("--grid", type=int, default=3, help="robustness/sensitivity: N x N cutouts (default 3)")
    p.add_argument("--seeds", type=int, default=None, help="robustness/sensitivity: seeds per cutout (3 / 1)")
    p.add_argument("--until", choices=STAGE_NAMES, help="stop after this stage")
    p.add_argument("--seed", nargs="+", default=[], choices=["background", "segmentation"],
                   help="take these stages from ground truth instead of running them")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--no-png", action="store_true")
    args = p.parse_args()

    default = {"simulation": "synthetic:blank", "radio": "dragns", "robustness": "kids",
               "sensitivity": "kids", "falsepos": "kids"}.get(args.experiment, "synthetic")
    dataset = args.dataset or default
    cfg = load_config(dataset, args.overrides + (["output.png=false"] if args.no_png else []))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / cfg["output"]["dir"] / f"{stamp}_{args.experiment or dataset.replace(':', '_')}"
    if args.experiment == "examples":
        from druid.examples import examples

        for path in examples(out, args.overrides):
            print(f"  wrote {path}")
        print(f"\nOutputs saved in {out}")
        return
    if args.experiment == "validate":
        from druid.validate import validate

        print("\n" + validate(load_config("synthetic", args.overrides + ["output.png=false"]), out))
        print(f"\nOutputs saved in {out}")
        return
    if args.experiment == "errorbars":
        from druid import robustness

        print("\n" + robustness.errorbars(out))
        print(f"\nOutputs saved in {out}")
        return
    if args.experiment == "falsepos":
        from druid import robustness

        if dataset != "kids":
            p.error("falsepos runs on --dataset kids")
        print("\n" + robustness.false_detections(cfg, out, grid=args.grid))
        print(f"\nOutputs saved in {out}")
        return
    if args.experiment in ("robustness", "sensitivity"):
        from druid import robustness

        if dataset != "kids":
            p.error("robustness / sensitivity run on --dataset kids")
        fn = robustness.robustness if args.experiment == "robustness" else robustness.sensitivity
        seeds = args.seeds or (3 if args.experiment == "robustness" else 1)
        print("\n" + fn(cfg, out, grid=args.grid, seeds=seeds))
        print(f"\nOutputs saved in {out}")
        return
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
        print("\nNo catalogue: a stage did not finish (see the status table above).")
        return
    truth = sample.truth["catalogue"]
    radius, width = cfg["evaluation"]["match_radius"], cfg["evaluation"]["mag_bin_width"]
    detections = {"DRUID": state["catalogue"]}
    if sim.get("compare_profound"):
        pf = profound_detections(sample.image, out / "profound", cfg)
        if pf is not None:
            detections["ProFound"] = pf
            (out / "profound").mkdir(parents=True, exist_ok=True)
            pf.to_csv(out / "profound" / "catalogue.csv", index=False)

    stars, comps = {}, {}
    for method, det in detections.items():
        stars[method] = evaluate.score_injection(truth, det, radius)
        comps[method] = evaluate.completeness(stars[method]["mag"], stars[method]["recovered"], width)
        sfx = "" if method == "DRUID" else f"_{method.lower()}"  # DRUID keeps the original file names
        rec = stars[method][stars[method]["recovered"]]
        true_mag, meas_mag = rec["mag"].to_numpy(), rec["measured_mag"].to_numpy()
        diff = evaluate.magnitude_difference(true_mag, meas_mag, width)
        comps[method].to_csv(out / f"completeness{sfx}.csv", index=False)
        diff.to_csv(out / f"magnitude_difference{sfx}.csv", index=False)
        plots.plot_magnitude_difference(true_mag, meas_mag, diff, out / f"magnitude_difference{sfx}.png")
        plots.plot_magnitude_histograms(truth["mag"], true_mag, meas_mag, out / f"magnitude_histograms{sfx}.png")
        if "flux_err" in det:
            ri, di, _ = evaluate.match_catalogues(truth, det, radius)
            snr = (det["flux"] / det["flux_err"]).to_numpy()[di]
            plots.plot_magnitude_difference_snr(snr, truth["mag"].to_numpy()[ri], det["mag"].to_numpy()[di],
                                                out / f"magnitude_difference_snr{sfx}.png")
        print(f"{method}: injected {len(truth)}, detected {len(det)}, matched {int(stars[method]['recovered'].sum())}")
    ref = {"DRUID": (25.0, paper.SIMULATION["druid_completeness_mag25"]),
           "ProFound": (25.0, paper.SIMULATION["profound_completeness_mag25"])}
    plots.plot_completeness(comps, out / "completeness.png", {k: v for k, v in ref.items() if k in comps})
    plots.plot_detections(sample.image, out / "detections.png", state["catalogue"], truth)
    pd.concat([s.assign(method=m) for m, s in stars.items()]).to_csv(out / "injected_stars.csv", index=False)
    print()
    print(paper.write(paper.simulation_table(stars), out, "Injection test: ours vs DRUID paper Sec. 4.3"))


def profound_detections(image, out_dir, cfg):
    """ProFound on an (injected) image with the paper's Sec. 4.2 settings, or
    None with a message if R/ProFound is not available."""
    try:
        _, cat, _ = run_profound_image(image, out_dir, preset="optical", pixcut=cfg["simulation"]["profound_pixcut"])
        return cat
    except (NotImplementedError, ImportError) as exc:
        print(f"  ProFound: skipped ({exc})")
    except Exception as exc:  # keep the DRUID results even if ProFound breaks
        print(f"  ProFound: FAILED ({type(exc).__name__}: {exc})")
    return None


def radio(samples, cfg, out, seed):
    """Paper experiment 2: DRUID vs PyBDSF vs ProFound residuals on 3CR sources."""
    summary, pooled, druid_cats, pybdsf_cats, profound_cats, beams, mosaic = {}, {}, {}, {}, {}, {}, []
    for s in samples:
        state, status = run_pipeline(s, cfg, out, seed=seed)
        print(status_table({s.name: status}))
        bg = state.get("background")
        if bg is None:
            print("  no background map, skipping residuals")
            continue
        # (labels, method's own residual or None): segmentation methods are
        # scored on the image with their source pixels masked, PyBDSF on
        # image - Gaussian model, as in the paper.
        found = {"druid": (state["labels"], None)} if "labels" in state else {}
        if "catalogue" in state:
            druid_cats[s.name] = state["catalogue"]
        for name, fn in (("pybdsf", run_pybdsf), ("profound", run_profound)):
            try:
                labels, cat, own_res = fn(s.image.meta.get("source_file"), out / s.name / name)
                found[name] = (labels, own_res)
                if name == "pybdsf":
                    pybdsf_cats[s.name] = cat
                else:
                    profound_cats[s.name] = cat
                (out / s.name / name).mkdir(parents=True, exist_ok=True)
                cat.to_csv(out / s.name / name / "catalogue.csv", index=False)
                print(f"  {name}: {len(cat)} sources")
            except (NotImplementedError, ImportError) as exc:
                print(f"  {name}: skipped ({exc})")
            except Exception as exc:  # a baseline failing should not lose the other results
                print(f"  {name}: FAILED ({type(exc).__name__}: {exc})")
        res = {}
        for name, (labels, own_res) in found.items():
            r = (own_res - bg.background) if own_res is not None else evaluate.residual(s.image.data, labels, bg.background)
            res[name] = r / bg.noise  # in units of the local noise (paper Fig. 9)
            pooled.setdefault(name, []).append(res[name][np.isfinite(res[name])])
        if res:
            plots.plot_residuals(res, out / s.name / "residuals.png")
        summary[s.name] = {k: evaluate.residual_stats(r, 1.0) for k, r in res.items()}
        if s.image.beam is not None:
            beams[s.name] = s.image.beam.area
        mosaic.append({"name": s.name, "image": s.image.data - bg.background, "noise": bg.noise,
                       "methods": {k: {"labels": labels, "residual": res[k],
                                       # PyBDSF's model = image - its residual (ch0 is the image as read)
                                       "model": (s.image.data - own_res) if own_res is not None else None}
                                   for k, (labels, own_res) in found.items()}})
    if pooled:  # all sources combined, as in paper Fig. 9
        summary["all"] = {k: evaluate.residual_stats(np.concatenate(v), 1.0) for k, v in pooled.items()}
        plots.plot_residual_distributions({k: np.concatenate(v) for k, v in pooled.items()},
                                          out / "residual_distribution.png")
    (out / "residual_stats.json").write_text(json.dumps(summary, indent=2))
    if mosaic:  # paper Fig. 8
        plots.plot_radio_mosaic(mosaic, out / "radio_mosaic.png")
    for name, st in summary.get("all", {}).items():
        print(f"  {name:9s} residual/noise: std {st.get('std', np.nan):.2f}  skew {st.get('skew', np.nan):.2f}  "
              f"frac > 3 sigma {st.get('frac_above_3sigma', np.nan):.4f}")
    if druid_cats:
        notes = ("Paper Table 3 'S (Jy)' values are sums of Jy/beam pixel values; compare them with "
                 "druid_pixel_sum. druid_S_Jy / pybdsf_S_Jy are flux densities (divided by the beam area, Eq. 4). "
                 "Paper Fig. 9 (residuals) is qualitative: DRUID close to Gaussian, PyBDSF over/under-subtracts; "
                 "see residual_stats.json.")
        print("\n" + paper.write(paper.radio_table(druid_cats, pybdsf_cats, profound_cats, beams), out,
                                  "3CR radio sources: ours vs DRUID paper Table 3", notes))


if __name__ == "__main__":
    main()
