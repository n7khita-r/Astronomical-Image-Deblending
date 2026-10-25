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
synthetic_pair      | TODO       | blocked     | blocked    | blocked      | blocked
```

- **ok**: the step worked
- **TODO**: that step isn't written yet
- **blocked**: an earlier step isn't done, so this one can't run
- **FAILED**: a real bug (the error is printed above the table)

Every step's output is saved in `results/<date>_<dataset>/<image>/`, with a
picture for each step: the background map, persistence diagram, hierarchy,
segmentation and the detected sources. **Look at these pictures to check
your step is doing the right thing.**

### Working on a step before the earlier ones exist

The fake images come with the true answer, so you can skip ahead:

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

1. Download into a `data/` folder (it's git-ignored, never commit it):
   - **KiDS**: tile `KIDS_20.4_-34.1`, r band, image + source catalogue, from
     https://kids.strw.leidenuniv.nl/DR4/access.php, into `data/kids/`
   - **Radio maps** 3C401, 3C295, 3C438, 3C452, 3C76.1 from
     https://www.jb.man.ac.uk/atlas/, saved as `data/dragns/3C401.fits` etc.
2. Check the `kids:` section of `config.yaml`: file names, catalogue column
   names, and which part of the tile to cut out (it's huge, we only read 2000×2000 pixels).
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

Until the pipeline is finished, add `--seed segmentation` to the simulation to
check the measuring and scoring parts on their own.

---

## What's in the repo

```
run.py              ← the only thing you run
config.yaml         ← all settings (thresholds, box sizes, data paths)
requirements.txt

druid/
  data.py           loading images, fake test images, adding fake stars     done
  background.py     1. background + noise maps                              TODO
  persistence.py    2. persistence diagram, keep only real peaks            TODO
  components.py     3. pixel region of each peak, which peak sits inside which, classes 0-4   TODO
  segmentation.py   4. final map of separate sources (the deblending)       TODO
  measure.py        5. size, brightness, position of each source            done (radio correction TODO)
  evaluate.py       comparing our results with the truth                     done
  plots.py          all the pictures                                         done
  baselines.py      running PyBDSF / ProFound for comparison                 TODO
  pipeline.py       runs steps 1-5 in order and saves outputs                done
```

Every unfinished function looks like this:

```python
def lifetime_filter(diagram, lifetime_limit=0.0, lifetime_limit_fraction=None):
    # TODO: drop components with birth - death < lifetime_limit ...
    todo("persistence.lifetime_filter")
```

To find them all: `grep -rn "TODO" druid/`. When you implement one, delete the
`# TODO` comment and the `todo(...)` line.

---

## Working together without merge conflicts

**1. Each of us owns different files.** Merge conflicts happen when two people
edit the same file. If you only edit your own files, git merges everything
automatically.

| File | Owner |
|---|---|
| `background.py` | |
| `persistence.py` | |
| `components.py` | |
| `segmentation.py`, `measure.py` (radio correction) | |
| `baselines.py` | |

Fill in the names and commit this table first.

**2. Don't change what a step returns without telling the other person.**
Each file's top comment says what it must return (e.g. persistence returns a
`Diagram` with birth ≥ death). The next step depends on that. Changing the
inside of your function is fine.

**3. Shared files, be careful:**
- `config.yaml`: only add or change settings under your own step's section.
- `pipeline.py`, `data.py`: tell the other person before editing.

**4. The everyday routine:**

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

**5. Never commit** the `data/` or `results/` folders, `.fits` files, or the
`.venv` folder. `.gitignore` already blocks these.

---

## Still to check

- The first time persistence runs, check its persistence-diagram picture: the
  peaks should be at the bright spots. If they're mirrored, cripser's row/column
  order is the other way round; fix `compute_persistence` in `persistence.py`.
- Paper settings in `config.yaml` (thresholds for KiDS and radio) were taken
  from the paper text. Check them against the PDF before final runs.
