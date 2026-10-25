"""Comparison source finders for the radio experiment. Each must return
(labels, catalogue DataFrame) in the same form as our pipeline."""

from __future__ import annotations

from druid import todo


def run_pybdsf(fits_path, out_dir, wavelets=True):
    # TODO: bdsf.process_image(fits_path, atrous_do=wavelets), export the island
    #       mask and source list, convert to (labels, DataFrame with x, y, flux, ...).
    #       ~1 hour per source with wavelets in the paper, so cache in out_dir.
    #       Needs `pip install bdsf` (plus gfortran + boost).
    todo("baselines.run_pybdsf")


def run_profound(fits_path, out_dir, pixcut=3):
    # TODO: via rpy2, run ProFound::profoundProFound(image, pixcut=pixcut) in R,
    #       bring back $segim and $segstats as (labels, DataFrame).
    #       Needs R + ProFound + `pip install rpy2`.
    todo("baselines.run_profound")
