# Handoff — 11 Nov 2026

**Status:** all of the proposal's implementation is done and every experiment
has been run on the full data. The report (LaTeX, Overleaf) and the slides
are being written now.

## What changed since the last push

- **ProFound works** (R, called through `Rscript`). It now runs in the KiDS
  injection test (single cutout and robustness, paper Sec. 4.2 settings:
  skycut 2, pixcut 3) and in the radio comparison. ProFound's peak positions
  are read off the image inside each ProFound segment, so its pixel
  convention doesn't matter. Install steps that actually worked are in the
  README ("Comparison tools").
- **Paper Fig. 8 mosaic**: `radio_mosaic.png` (image + segmentation and
  residual for DRUID, ProFound, PyBDSF, one row per source).
- **`--experiment validate`**: 35 checks on synthetic data (estimators vs
  numpy/scipy/astropy, kernels vs scipy, cripser conventions, background maps,
  every synthetic scene vs its known answer). **35/35 pass.**
- **`--experiment examples`**: report figures (blended KiDS sources with their
  persistence diagram and component tree, a KiDS overview, each 3CR source
  stage by stage).

## Results (`results/`, batch of 11 Nov, 18:00–18:28)

| Run | Folder | Headline |
|---|---|---|
| validate | `20261111_180032_validate` | 35/35 checks pass |
| examples | `20261111_180034_examples` | figures only |
| synthetic | `20261111_180043_synthetic` | stage-by-stage pictures |
| simulation (1 cutout) | `20261111_180049_simulation` | completeness at mag 25: DRUID 81%, ProFound 56% |
| radio | `20261111_180112_radio` | 3C401, 3C452, 3C76.1 match the paper to <0.1%; residual std (in noise units, all sources): DRUID 0.80, ProFound 0.80, PyBDSF 2.99 |
| sensitivity | `20261111_182545_sensitivity` | completeness at 25 moves 61–78% with lifetime fraction / smoothing |
| robustness (27 runs) | `20261111_182712_robustness` | **mag 25: DRUID 80% [78, 82] (paper 83%), ProFound 54% [52, 56] (paper 28%)**; mag 24.5: DRUID 89%, ProFound 90% (paper 90%) |

Each folder has `paper_comparison.md` (our numbers next to the paper's).
`results/run_log.txt` is the full console log. The `.npy` stage arrays are not
committed; rerun to regenerate them.

## Open questions (for the report's discussion)

1. **3C295 and 3C438 come out ~2x the paper's flux.** ProFound is also ~2x
   the paper's *ProFound* values for exactly these two sources (40.4 vs 22.0,
   72.1 vs 34.9), while our DRUID and ProFound agree with each other. So
   probably our Atlas maps for these two are not the ones the paper used
   (different frequency/resolution), rather than a DRUID bug. To confirm:
   compare each map's header (frequency, beam) with the values in `druid/paper.py`.
2. **ProFound is much better at mag 25 than in the paper (54% vs 28%).** We
   only know two of the paper's ProFound settings (skycut, pixcut); the rest
   are ProFound defaults. Their Appendix A2 settings would be needed to match.
3. **Cutout-to-cutout spread is large** (DRUID 50–85%, ProFound 31–64% at
   mag 25); see `cutouts.png`. A single cutout is not enough for a fair number.

## To reproduce

Data and ProFound install: README. Then the run list under README
"Still to do". Radio (PyBDSF) takes ~25 min; everything else is minutes.
