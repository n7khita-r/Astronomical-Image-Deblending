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

### The two experiments from the paper

```bash
python run.py --experiment simulation            # add fake stars, check how many we find
python run.py --experiment simulation --dataset kids
python run.py --experiment radio                 # compare with PyBDSF and ProFound
```

The simulation writes `completeness.csv/png` and `magnitude_difference.csv/png`
(paper Figs 5-6), `magnitude_histograms.png` (Fig. 4) and
`magnitude_difference_snr.png` (Fig. 7). The radio experiment writes each
method's catalogue, residual images per source, and `residual_distribution.png`
+ `residual_stats.json` (residuals in units of the local noise, pooled over
sources: paper Fig. 9). Both also write `paper_comparison.md/.csv`: our numbers
next to the paper's (reference values are in `druid/paper.py`).

**Making the injection test robust** (`druid/robustness.py`):

```bash
python run.py --experiment robustness --set components.min_area=3    # 3x3 cutouts x 3 seeds, ~75 s
python run.py --experiment sensitivity --set components.min_area=3   # one setting changed at a time, ~90 s
```

`robustness` repeats the injection test on a grid of cutouts spread over the
usable tile (inside the paper's 1000 px border, below the last row on disk)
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

**Comparison tools** (radio experiment; each is skipped with a message if missing):
- PyBDSF: `pip install bdsf` (there are prebuilt wheels for Linux). PyBDSF
  1.14 breaks on NumPy >= 2.5; `baselines.py` works around it.
- ProFound: install R, then in R `install.packages(c("ProFound", "jsonlite"))`.
  It's called through `Rscript`, no rpy2 needed. Not tested yet (no R on
  Veena's machine): check the first run's output, especially the x/y offset.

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
  baselines.py      running PyBDSF / ProFound for comparison                 done (ProFound untested)
  pipeline.py       runs steps 1-5 in order and saves outputs                done
  paper.py          the paper's reported numbers + comparison tables         done
  robustness.py     injection test over many cutouts/seeds + sensitivity     done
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

## Still to do

Checked against the proposal (`DIP_modified_proposal.pdf`). The pipeline, the
synthetic scenes, the KiDS injection test and the radio comparison with
PyBDSF all run and agree with the paper. What's left:

**ProFound comparison** (proposal: "compared with ProFound and PyBDSF")
- Install R and ProFound (see "Comparison tools"), run
  `python run.py --experiment radio`, and check the first ProFound output
  (especially the half-pixel x/y offset in `baselines.run_profound`).
- The paper also ran ProFound on the injection test (its Figs 4-7 compare
  DRUID with ProFound). `run.py simulation()` doesn't do this yet:
  `run_profound` needs a FITS file, so the injected image has to be written
  to disk first (with the WCS of the cutout).

**Paper-style figures** (proposal deliverables 3 and 5)
- Fig. 8 mosaic: for each 3CR source, image + DRUID contours, DRUID residual,
  image + ProFound contours, ProFound residual, PyBDSF Gaussians, PyBDSF residual.

**Comparison with the paper** (proposal objectives 5 and 6)
- The tables are generated (`paper_comparison.md` in each experiment folder).
  Once ProFound runs, add its columns to `druid/paper.py`'s tables.
- Write up the differences: the paper's Table 3 fluxes are pixel sums in
  Jy/beam (ours match to <0.1% for 3C401, 3C452, 3C76.1); 3C295 and 3C438
  come out ~2x the paper's DRUID value; thresholds must use the smoothed
  image's noise.

**Report and presentation** (deliverables 6 and 7)
- Algorithm, implementation choices (section above), experiments, results,
  limitations, possible improvements. Short presentation / demo.

**Housekeeping**
- Fill in the ownership table above, then commit and push.
- The KiDS image on disk is 92% of the file (the server drops connections
  after ~64 min and can't resume). The centre cutout is complete; a cutout
  in the top ~1700 rows of the tile would not be.
