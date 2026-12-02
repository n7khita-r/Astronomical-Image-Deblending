# Astronomical Image Deblending with Persistent Homology

A from-scratch reproduction of **DRUID: Source Detection and Deblending in
Astronomical Images with Persistent Homology** (Shaw et al., 2025,
*RAS Techniques and Instruments* **4**, rzaf006).

Nikhita Ravi (2024114003) · Veena Ramadas (2024117008)

- `report.pdf` — the written report
- `presentation.pdf` — the presentation

## What this is

A source finder has to locate stars and galaxies in a sky image and then
separate the ones whose light overlaps. DRUID does this by sweeping an
intensity threshold downward: each local maximum is *born* as a connected
component and *dies* when it merges into a brighter neighbour. How long a
component survives measures its significance, and the merge events record
which source sits inside which. One computation gives both.

We reimplemented the method from the paper's text alone and repeated two of its experiments: a point-source injection
test on a KiDS optical tile (compared against ProFound) and segmentation of
five extended radio galaxies (compared against ProFound and PyBDSF).

## Results at a glance

**Injection test** — 9 cutouts × 3 seeds = 27 runs, 19,710 injected stars.
Intervals are 16–84% bootstrap over the 9 cutouts (the seeds of one cutout
share its sky, so they are not independent).

| | Ours | Paper |
|---|---|---|
| DRUID completeness at mag 25 | **80%** [76.5, 83.5] | 83% |
| DRUID completeness at mag 24.5 | 89.5% [88.0, 91.1] | — |
| ProFound completeness at mag 25 | 54% [51.2, 56.9] | 28% |
| ProFound completeness at mag 24.5 | 90% [89.0, 91.3] | 90% |
| DRUID median Δmag, bright (< 23) | −0.004 | ≈ 0 |
| DRUID median Δmag, faint (≥ 24.5) | −0.18 | negative |

DRUID lands 3 points below the paper, within the spread between individual
cutouts (50–85%); the eight cutouts without a saturated star average 83.4%.

**Radio galaxies** — integrated pixel sums against the paper's Table 3:

| Source | Ours | Paper | |
|---|---|---|---|
| 3C401 | 58.6 | 58.6 | agrees to 0.1% |
| 3C452 | 251.2 | 251.3 | agrees to 0.1% |
| 3C76.1 | 35.5 | 35.5 | agrees to 0.1% |
| 3C295 | 40.4 | 18.3 | paper value = one lobe |
| 3C438 | 71.5 | 36.7 | paper value = one lobe |

For 3C295 and 3C438 our totals are twice the paper's. Our PyBDSF totals
match the paper's PyBDSF column (within 2% for four sources, 9% for 3C452),
so the maps and flux scale are the same, and the paper's DRUID and ProFound
values match exactly one lobe of each source in our catalogues. The paper's
Table 3 therefore appears to list one lobe rather than the whole source.

Pooled residuals are near-Gaussian for DRUID (σ = 0.80, skew 0.15, 0.03% of
pixels above 3σ) and heavy-tailed for PyBDSF (σ = 2.99, skew −5.9, 0.57%
above 3σ). The comparison is not like for like: DRUID is scored on the pixels
outside its masks, PyBDSF on the image minus its Gaussian model.

**Sensitivity** — the result depends most on the lifetime fraction and the
smoothing scale; the detection threshold, minimum area and CFD variant have
no measurable effect. At the paper's settings 3.3% of detections are false
(DRUID on the inverted image); a lifetime fraction of 1.5 raises completeness
but makes 46% of detections false. See `results/*_sensitivity/` and
`results/*_falsepos/`.

## What we implemented

The only external library doing any of DRUID's own work is **Cubical Ripser**,
which computes the raw persistence pairs. It returns a list of
(birth level, death level, peak pixel) triples.

Written from scratch:

- the three background/noise estimators and the box-grid interpolation
- circular (PSF) and elliptical (radio beam) Gaussian models, used for star
  injection and the beam correction, and the smoothed-image noise map
- all filtering of the persistence diagram (thresholds, lifetime cuts)
- reconstruction of each component's pixel footprint from its death level
- the containment hierarchy and the first-destruction correction
- source classification (classes 0–4)
- the segmentation map and steepest-ascent island filling
- flux measurement, the Eq. 5 beam correction and magnitudes
- the whole evaluation: injection, matching, completeness, bootstrapping
- ProFound and PyBDSF wrappers for the comparisons

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The validation suite builds its own synthetic
scenes and checks every stage against an independent implementation or a
known answer:

```bash
python run.py --experiment validate      # a few seconds, writes validation.md
```

To watch the pipeline run stage by stage on synthetic scenes, with a figure
saved for each stage:

```bash
python run.py                            # all six scenes
python run.py --dataset synthetic:nested # just one
```

## Reproducing the full results

The datasets are not committed (the KiDS image alone is 1.5 GB). Download
them with `bash download_data.sh`, which runs these commands:

```bash
mkdir -p data/kids data/dragns

# KiDS DR4 tile KIDS_20.4_-34.1, r band.
# Links come from the wget scripts at https://kids.strw.leidenuniv.nl/DR4/access.php
wget -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_sci.fits
wget -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_src.fits

# 3CR radio maps from the Atlas of DRAGNs (https://www.jb.man.ac.uk/atlas/).
# 3C76.1 is filed as 3C76P1 there.
for s in 3C401 3C295 3C438 3C452 3C76P1; do
  curl -s https://www.jb.man.ac.uk/atlas/fits/$s.gz | gunzip > data/dragns/${s/P/.}.fits
done
```

```bash
python run.py --experiment validate
python run.py --experiment examples                                              # report figures
python run.py --experiment simulation  --dataset kids --set components.min_area=3
python run.py --experiment robustness  --set components.min_area=3               # ~4 min
python run.py --experiment sensitivity --set components.min_area=3               # ~90 s
python run.py --experiment errorbars                                             # cutout-level error bars
python run.py --experiment falsepos    --set components.min_area=3               # ~5 min, false detections
python run.py --experiment radio                                                 # ~25 min (PyBDSF)
```

`min_area=3` is the paper's injection-test value (Appendix A1); `config.yaml`
holds 5, which the paper uses for its full-tile catalogue (Appendix D1).

Useful flags: `--grid N` and `--seeds K` resize the robustness grid,
`--until <stage>` stops early, `--set a.b=c` overrides any setting for one
run, `--no-png` skips figures.

## Repository layout

```
run.py              single entry point for every experiment
download_data.sh    downloads the real KiDS and 3CR data into data/
config.yaml         all settings: thresholds, box sizes, dataset paths
requirements.txt

druid/
  data.py           image loading, synthetic scenes, star injection
  background.py     stage 1 — background and noise maps
  persistence.py    stage 2 — persistence diagram and its filtering
  components.py     stage 3 — pixel regions, hierarchy, CFD, classes 0–4
  segmentation.py   stage 4 — the segmentation map (the deblending itself)
  measure.py        stage 5 — flux, position, magnitude, Eq. 5 correction
  pipeline.py       runs stages 1–5 in order and saves every intermediate
  evaluate.py       matching detections to truth, completeness
  robustness.py     injection test over many cutouts/seeds, sensitivity sweep
  validate.py       the 48 correctness checks
  baselines.py      ProFound and PyBDSF wrappers
  paper.py          the paper's published numbers and comparison tables
  plots.py          all figures
  examples.py       report-ready example figures

results/            committed outputs, one directory per run (new runs are
                    git-ignored; commit a final one with `git add -f results/<dir>`)
  *_validate/       validation.md — 48/48 PASS
  *_robustness/     the headline injection-test numbers
  *_sensitivity/    one-setting-at-a-time sweep
  *_errorbars/      completeness with error bars from resampling whole cutouts
  *_falsepos/       false detections (DRUID on the inverted image)
  *_radio/          3CR catalogues, mosaic, residual statistics
  *_simulation/     single-cutout injection test
  *_synthetic/      every stage's output on the six synthetic test scenes
  *_examples/       figures used in the report
  baseline_cache/   cached ProFound/PyBDSF output, keyed by image hash (local only)
```

## Implementation decisions

**Connectivity.** Cubical Ripser uses 4-connectivity, so component regions
use it too. Diagonal neighbours are separate components.

**Thresholds and noise.** Noise is read from the noise map at the peak pixel
for detection and at the merge pixel for analysis. The never-dying component
(the image's brightest peak) gets its death set to the analysis threshold.

**Smoothing and the noise scale.** The paper smooths before computing
persistence (1.5 px optical, 1 px radio) but does not say which noise the
σ-thresholds refer to. We take them to refer to the *smoothed* image, whose
noise is roughly 5× lower. Using raw pixel noise instead made the injection test a
full magnitude shallower than the paper (2% completeness at mag 24.5–25
against the paper's ~83%); with the smoothed noise we get 85% there. We found
this by comparing with the paper's result, so it is a calibration choice
informed by the paper, not something the paper states. Flux errors and radio
residuals still use the raw noise.

**First-destruction correction.** The paper describes CFD only for the
brightest peak of each island. We apply it to every component with children,
because otherwise a non-brightest peak that has absorbed a smaller one has no
region of its own and is lost entirely. Setting
`components.first_destruction_correction: brightest` restores the paper's
literal version; the sensitivity sweep shows it changes nothing on the
injection test, where stars are mostly isolated.

**Island filling.** For radio we assign all island emission to sources:
each unlabelled pixel climbs to its brightest neighbour until it reaches a
source, and joins it (steepest ascent). Nearest-source
and priority-flood watershed were tried first; both cut straight-line
boundaries across the smooth slopes of the 3CR lobes.

**Eq. 5 beam correction.** The model beam is centred on the peak pixel and
compared against the union of *all* source masks, not just the source's own.
Beam falling on a touching neighbour is already counted in that neighbour's
flux; using the source's own mask alone overcounted 3C438 and 3C76.1 by
30–40%.

## Baselines

Both comparison tools are optional — each experiment skips them with a
message if they are missing.

**PyBDSF**: `pip install bdsf`. Version 1.14 breaks on NumPy ≥ 2.5;
`baselines.py` works around it.

**ProFound** (R). The CRAN and `remotes::install_github` routes both failed
for us, so install from the GitHub tarballs — it needs the author's fork of
`imager`. Compiling takes 10–20 minutes.

```bash
sudo apt install -y r-base r-base-dev build-essential gfortran \
  libcurl4-openssl-dev libssl-dev libxml2-dev libfftw3-dev libgsl-dev \
  libtiff5-dev libx11-dev libpng-dev libjpeg-dev

sudo Rscript -e '
r <- "https://cloud.r-project.org"
install.packages(c("jsonlite", "Rcpp", "RcppArmadillo", "magicaxis", "celestial",
                   "data.table", "foreach", "stringr", "png", "jpeg",
                   "readbitmap", "purrr", "downloader", "magrittr"), repos = r)
install.packages("https://github.com/asgr/imager/archive/HEAD.tar.gz", repos = NULL, type = "source")
install.packages("https://github.com/asgr/ProFound/archive/HEAD.tar.gz", repos = NULL, type = "source")
'
Rscript -e 'library(ProFound); print(packageVersion("ProFound"))'
```

