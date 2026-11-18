# Astronomical Image Deblending (DRUID reproduction)

We're reproducing the paper *DRUID: Source Detection and Deblending in
Astronomical Images with Persistent Homology* (Shaw et al., 2025).

The idea: take a sky image, find the stars and galaxies in it, and split
apart the ones that overlap. We use persistent homology to see which bright
peaks are real sources and how they nest inside each other.

Nikhita Ravi · Veena Ramadas

---

## Setting up (once)

```bash
cd DIP-project
python3 -m venv .venv
source .venv/bin/activate          # do this every time you open a new terminal
pip install -r requirements.txt
```

---

## Running it

```bash
python run.py
```

This runs the pipeline on six small fake images (`synthetic` scenes) where we
know the right answer. It prints a table like this:

```
sample              | background | persistence | components | segmentation | measure
synthetic_pair      | ok         | ok          | ok         | ok           | ok
```

- **ok**: the step worked
- **TODO**: that step isn't written yet
- **blocked**: an earlier step isn't done, so this one can't run
- **FAILED**: a real bug (the error is printed above the table)

Every step's output is saved in `results/<date>_<dataset>/<image>/`, with a
picture for each step: the background map, persistence diagram, hierarchy,
segmentation and the detected sources. **Look at these pictures to check
your step is doing the right thing.**

### Testing one step in isolation

The fake images come with the true answer, so you can skip earlier steps:

```bash
python run.py --seed background                  # use the true background, start from persistence
python run.py --seed background segmentation     # also use the true segmentation (tests measure)
```

### Other useful options

```bash
python run.py --dataset synthetic:pair           # just one fake image
                                                 # (single, separated, pair, nested, field, gradient)
python run.py --until components                 # stop after a step
python run.py --set persistence.lifetime_limit=2 # change a setting just for this run
python run.py --no-png                           # faster, no pictures
```

### Real data

1. Download into a `data/` folder (it's git-ignored, never commit it). From
   the project folder:

```bash
# KiDS DR4 tile KIDS_20.4_-34.1, r band (links from the wget scripts on
# https://kids.strw.leidenuniv.nl/DR4/access.php). Image 1.5 GB, source list 74 MB.
mkdir -p data/kids data/dragns
wget -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_sci.fits
wget -P data/kids http://ds.astro.rug.astro-wise.org:8000/KiDS_DR4.0_20.4_-34.1_r_src.fits

# 3CR radio maps from the Atlas of DRAGNs (https://www.jb.man.ac.uk/atlas/).
# The main map on each source's page is the one in the paper's Table 3
# (same frequency and beam). They come gzipped; 3C76.1 is called 3C76P1 there.
for s in 3C401 3C295 3C438 3C452 3C76P1; do
  curl -s https://www.jb.man.ac.uk/atlas/fits/$s.gz | gunzip > data/dragns/${s/P/.}.fits
done
```

   These old AIPS maps have no `BMAJ` keyword; the beam is read from their
   HISTORY lines instead (`read_fits` handles it).
2. The `kids:` section of `config.yaml` is already set up for these files
   (column names and zero point checked against the real headers). Only
   `cutout_size` / `cutout_center_radec` choose which part of the tile is read.
3. Run:

```bash
python run.py --dataset kids
python run.py --dataset dragns                   # or dragns:3C401
python run.py --dataset path/to/any_image.fits
```

### Checking the pipeline on synthetic data

```bash
python run.py --experiment validate              # a few seconds
```

Every check the proposal promised, in one table (`validation.md`, with
PASS/FAIL per row): the estimators against numpy / scipy / astropy, the
Gaussian kernels against scipy, cripser's conventions, the background maps
against the true background, and every synthetic scene against its known
answer (islands, number of sources, positions, fluxes, hierarchy).
`validation_scenes.png` shows each scene with its segmentation.

### Example figures for the report

```bash
python run.py --experiment examples              # about a minute
```

Saves zoomed, report-ready pictures (`druid/examples.py`): `kids_blends.png`
(a few blended KiDS sources: image, our segmentation, their persistence
diagram and component tree), `kids_overview.png` (a 500 x 500 px patch with
the segmentation), `radio_<source>.png` (each 3CR source through the
pipeline stage by stage) and `synthetic_nested.png`.

### The experiments from the paper

```bash
python run.py --experiment simulation --dataset kids --set components.min_area=3   # one cutout
python run.py --experiment radio                 # 3CR sources: DRUID vs PyBDSF vs ProFound
```

The simulation runs DRUID **and ProFound** on the same injected image
(paper Sec. 4.2: ProFound with skycut = 2, pixcut = 3; both matched on peak
positions within 2.5 px) and writes `completeness.csv/png` (both methods,
paper Figs 5-6), `magnitude_difference[_profound].csv/png`,
`magnitude_histograms[_profound].png` (Fig. 4) and
`magnitude_difference_snr[_profound].png` (Fig. 7). The radio experiment
writes each method's catalogue, `radio_mosaic.png` (paper Fig. 8: image +
segmentation and residual for DRUID, ProFound and PyBDSF, one row per
source), residual images per source, and `residual_distribution.png` +
`residual_stats.json` (residuals in units of the local noise, pooled over
sources: paper Fig. 9). Both also write `paper_comparison.md/.csv`: our
numbers next to the paper's (reference values are in `druid/paper.py`).
Set `simulation.compare_profound: false` in `config.yaml` to skip ProFound.

**Making the injection test robust** (`druid/robustness.py`):

```bash
python run.py --experiment robustness --set components.min_area=3    # 3x3 cutouts x 3 seeds, ~75 s + ProFound
python run.py --experiment sensitivity --set components.min_area=3   # one setting changed at a time, ~90 s
```

`robustness` repeats the injection test (DRUID and ProFound) on a grid of
cutouts spread over the usable tile (inside the paper's 1000 px border, below the last row on disk)
with several seeds each, and pools them: `completeness_pooled.csv/png` (with
a bootstrap band over runs), `cutouts.png` (where each cutout is and how it
did), `runs.csv`, `injected_stars.csv`, `paper_comparison.md`. `--grid N` and
`--seeds K` change the size. `sensitivity` re-runs the diagonal cutouts with
one setting changed (list in `robustness.SENSITIVITY`) and writes
`sensitivity.csv`.

Results so far (9 cutouts x 3 seeds, 19,710 injected stars): completeness at
mag 25 is 80% (16-84%: 79-82%), paper 83%. One cutout (top right) holds a
saturated star whose glare raises the local noise ~780x; it reaches only
62%. Without it the pooled value is 83% (82-83%), but that cut was made after
seeing the result, so quote the 80% and use the star to explain the spread.
Lifetime fraction and smoothing move the result most (64-80%, 66-77% over the
values tried); the baseline uses the paper's values, which sit in the middle.

**Comparison tools** (each is skipped with a message if missing):
- PyBDSF: `pip install bdsf` (prebuilt wheels for Linux). PyBDSF 1.14 breaks
  on NumPy >= 2.5; `baselines.py` works around it.
- ProFound (R). The CRAN / `remotes::install_github` routes kept failing, so
  install from the GitHub tarballs (it needs the author's fork of `imager`).
  Compiling takes 10-20 min; don't interrupt it:

```bash
sudo apt install -y r-base r-base-dev build-essential gfortran libcurl4-openssl-dev libssl-dev \
  libxml2-dev libfftw3-dev libgsl-dev libtiff5-dev libx11-dev libpng-dev libjpeg-dev
sudo -v
sudo Rscript -e '
r <- "https://cloud.r-project.org"
install.packages(c("jsonlite", "Rcpp", "RcppArmadillo", "magicaxis", "celestial", "data.table", "foreach",
                   "stringr", "png", "jpeg", "readbitmap", "purrr", "downloader", "magrittr"), repos = r)
install.packages("https://github.com/asgr/imager/archive/HEAD.tar.gz", repos = NULL, type = "source")
install.packages("https://github.com/asgr/ProFound/archive/HEAD.tar.gz", repos = NULL, type = "source")
'
Rscript -e 'library(ProFound); print(packageVersion("ProFound"))'   # check
```

  ProFound is called through `Rscript` with raw binary I/O (no rpy2). Its
  peak positions are read off the image inside each ProFound segment, so they
  don't depend on ProFound's pixel-coordinate convention.

---

## What's in the repo

```
run.py              ← the only thing you run
config.yaml         ← all settings (thresholds, box sizes, data paths)
requirements.txt

druid/
  data.py           loading images, fake test images, adding fake stars     done
  background.py     1. background + noise maps                              done
  persistence.py    2. persistence diagram, keep only real peaks            done
  components.py     3. pixel region of each peak, which peak sits inside which, classes 0-4   done
  segmentation.py   4. final map of separate sources (the deblending)       done
  measure.py        5. size, brightness, position of each source + Eq. 5    done
  evaluate.py       comparing our results with the truth                     done
  plots.py          all the pictures                                         done
  baselines.py      running PyBDSF / ProFound for comparison                 done
  pipeline.py       runs steps 1-5 in order and saves outputs                done
  paper.py          the paper's reported numbers + comparison tables         done
  robustness.py     injection test over many cutouts/seeds + sensitivity     done
  validate.py       checks on synthetic data (--experiment validate)         done
  examples.py       example figures for the report (--experiment examples)   done
```

If you add a new unfinished function, give it the body `todo("module.name")`
(from `druid import todo`): the pipeline then shows that stage as TODO
instead of crashing.

### Implementation choices (for the report)

Where the paper doesn't say exactly what to do, this is what we did:

- **Filtration**: the background-subtracted image is negated for cripser
  (bright pixels first); NaN pixels enter last. cripser uses 4-connectivity, so
  component masks use 4-connectivity as well.
- **Thresholds**: noise is read from the noise map at the peak (detection)
  and at the merge pixel (analysis); the never-dying component gets
  death = analysis threshold. `lifetime_limit_fraction` keeps birth/death > value.
- **Component region** = 4-connected part of `data > death` containing the
  peak. Parent = the smallest such region (highest death below its own) that
  contains the peak.
- **First-destruction correction**: the paper only describes it for the
  brightest peak of an island. We apply it to every component that has
  children (`components.first_destruction_correction: all`), because otherwise
  a non-brightest peak that has swallowed a smaller one (class 3) has no
  region of its own and is lost as a source. `brightest` gives the paper's
  literal version.
- **Sources** = classes 0, 1, 2 (as the paper does for the simulation and
  KiDS). These regions never overlap. For radio we also set `fill_islands`,
  which shares the faint emission between them out to the sources, so the
  whole island is accounted for: each pixel climbs to its brightest neighbour
  until it reaches a source (catchment basins). We tried nearest-source and
  priority-flood watershed first; both drew straight-line boundaries on the
  smooth slopes of the 3CR lobes.
- **Eq. 5 correction**: the model beam/PSF is centred on the peak pixel. Used
  for radio (with the Jy/beam to Jy conversion, Eq. 4) and, as in the paper's
  optical mode, with the PSF on optical data. On the injection test it takes
  the median magnitude offset from +0.2-0.5 mag to within 0.02 mag down to mag 24.5.
  The beam is compared with the union of *all* source regions, not just the
  source's own: beam falling on a touching neighbour is already counted in
  the neighbour's flux (with filled islands, own-mask-only overcounted
  3C438 and 3C76.1 by 30-40%).
- **Smoothing** (`persistence.smooth_sigma`): the paper's appendix configs
  smooth before computing PH (1.5 px optical, 1 px radio); the KiDS and radio
  settings in `config.yaml` do the same. The detection/analysis thresholds are
  then in units of the *smoothed* image's noise (`Background.detection_noise`),
  which is ~5x lower than the raw pixel noise for 1.5 px. Using the raw noise
  instead made the KiDS injection test 1 mag shallower than the paper (2%
  completeness at mag 24.5-25 instead of ~83%); with the smoothed noise we get
  85% there, matching the paper. Flux errors and radio residuals still use the
  raw noise.

---

```bash
git pull                          # start of every session: get the other person's work
# ... work on your file ...
python run.py                     # make sure nothing says FAILED
git add druid/your_file.py
git commit -m "background: MAD estimator"
git pull                          # get their latest before pushing
git push
```

Commit small and often, and **always `git pull` before you start and before
you push**. If you ever do get a conflict, it'll only be in a shared file:
open it, keep both changes, and commit.

---

## Status

Implementation and experiments are done. The final results are committed in
`results/` (each folder has a `paper_comparison.md`; `results/run_log.txt` is
the console log; `.npy` stage arrays are not committed):

| Run | Folder | Headline |
|---|---|---|
| validate | `20261111_180032_validate` | 35/35 checks pass |
| examples | `20261111_184025_examples` | report figures |
| synthetic | `20261111_180043_synthetic` | stage-by-stage pictures |
| simulation (1 cutout) | `20261111_180049_simulation` | completeness at mag 25: DRUID 81%, ProFound 56% |
| radio | `20261111_180112_radio` | 3C401, 3C452, 3C76.1 match paper Table 3 to <0.1%; residual std (noise units): DRUID 0.80, ProFound 0.80, PyBDSF 2.99 |
| sensitivity | `20261111_182545_sensitivity` | completeness at mag 25 moves 61-78% with lifetime fraction / smoothing |
| robustness (27 runs) | `20261111_182712_robustness` | mag 25: DRUID 80% [78, 82] (paper 83%), ProFound 54% [52, 56] (paper 28%) |

`results/` is git-ignored, so new runs are never committed by accident; to
add a new final result, `git add -f results/<folder>`.

To reproduce every result (with the data downloaded and ProFound installed):

```bash
python run.py --experiment validate
python run.py --experiment examples                                            # example figures
python run.py --dataset synthetic                                              # stage-by-stage pictures
python run.py --experiment simulation --dataset kids --set components.min_area=3
python run.py --experiment radio                                               # ~25 min (PyBDSF)
python run.py --experiment sensitivity --set components.min_area=3
python run.py --experiment robustness --set components.min_area=3              # ~4 min with ProFound
```

Still to do: the report and the presentation.
