"""Numbers reported in the DRUID paper (Shaw et al. 2025) and tables that put
our results next to them. Each experiment in run.py writes
`paper_comparison.md` (and .csv) to its output folder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Sec. 4.3: completeness of the KiDS injection test.
SIMULATION = {
    "druid_completeness_mag25": 0.83,     # "DRUID has completeness of 83 per cent at a magnitude of 25"
    "profound_completeness_mag25": 0.28,  # "compared to ProFound which has a completeness of 28 per cent"
    "profound_90pct_mag": 24.5,           # "ProFound reaches 90 per cent completeness at 24.5 magnitude"
}

# Table 3: flux density S (Jy) per 3CR source from each method. Our pixel sums
# match the DRUID column for 3C401, 3C452 and 3C76.1, i.e. these are sums of
# Jy/beam pixel values, not divided by the beam area (Eq. 4).
TABLE3 = pd.DataFrame(
    [("3C76.1", 4.9, 1477, 35.5, 36.4, 38.1),
     ("3C295", 0.2, 8711, 18.3, 22.0, 41.2),
     ("3C452", 6.0, 1413, 251.3, 249.8, 278.7),
     ("3C438", 0.29, 1534, 36.7, 34.9, 78.1),
     ("3C401", 0.35, 1534, 58.6, 60.7, 71.2)],
    columns=["source", "beam_arcsec", "freq_MHz", "druid", "profound", "pybdsf"],
).set_index("source")


def _completeness_around(mags, matched, centre, half_width=0.25):
    sel = (mags >= centre - half_width) & (mags < centre + half_width)
    return (float(matched[sel].mean()) if sel.any() else np.nan), int(sel.sum())


# What the paper says for each (method, quantity) of the injection test.
SIMULATION_REFERENCE = {
    ("DRUID", "c25"): "83%", ("ProFound", "c25"): "28%",
    ("DRUID", "c245"): "-", ("ProFound", "c245"): "90%",
    ("DRUID", "bright"): "tight linear relation (Fig. 5)", ("ProFound", "bright"): "tight linear relation (Fig. 5)",
    ("DRUID", "faint"): "negative: faint sources measured too bright (Fig. 7)",
    ("ProFound", "faint"): "see Fig. 7",
}


def simulation_table(stars_by_method: dict) -> pd.DataFrame:
    """Our injection-test results against Sec. 4.3, one block per method.

    stars_by_method: {method: DataFrame from evaluate.score_injection}."""
    rows = []
    for method, stars in stars_by_method.items():
        mags, matched = stars["mag"].to_numpy(float), stars["recovered"].to_numpy(bool)
        c25, n25 = _completeness_around(mags, matched, 25.0)
        c245, n245 = _completeness_around(mags, matched, 24.5)
        rec = stars[stars["recovered"]]
        diff = (rec["measured_mag"] - rec["mag"]).to_numpy(float)
        tm = rec["mag"].to_numpy(float)
        bright = diff[(tm < 23) & np.isfinite(diff)]
        faint = diff[(tm >= 24.5) & np.isfinite(diff)]
        ref = lambda q: SIMULATION_REFERENCE.get((method, q), "-")  # noqa: E731
        rows += [
            (method, "completeness at mag 25 (24.75-25.25)", f"{c25:.0%} (n={n25})", ref("c25")),
            (method, "completeness at mag 24.5 (24.25-24.75)", f"{c245:.0%} (n={n245})", ref("c245")),
            (method, "overall completeness", f"{matched.mean():.0%} of {len(mags)}", "-"),
            (method, "median measured - input mag, input < 23",
             f"{np.median(bright):+.3f}" if len(bright) else "-", ref("bright")),
            (method, "median measured - input mag, input >= 24.5",
             f"{np.median(faint):+.3f}" if len(faint) else "-", ref("faint")),
        ]
    return pd.DataFrame(rows, columns=["method", "quantity", "ours", "paper"])


def radio_table(catalogues: dict, pybdsf_catalogues: dict | None = None,
                profound_catalogues: dict | None = None, beams: dict | None = None) -> pd.DataFrame:
    """Per 3CR source: our DRUID flux (as pixel sum like the paper's Table 3,
    and as a real flux density in Jy), PyBDSF's and ProFound's, and the
    paper's values.

    catalogues: {source: DRUID catalogue with flux and flux_uncorrected}.
    profound_catalogues: ProFound's flux is a plain pixel sum (Jy/beam), so it
    is reported both as is (comparable with the paper's Table 3) and divided by
    the beam area (`beams`: {source: beam area in pixels}) to give Jy."""
    rows = []
    for src, cat in catalogues.items():
        ref = TABLE3.loc[src] if src in TABLE3.index else None
        pix = float(cat["flux_uncorrected"].sum()) if "flux_uncorrected" in cat else np.nan
        row = {"source": src, "druid_pixel_sum": pix, "paper_druid": ref["druid"] if ref is not None else np.nan,
               "ratio_ours/paper": pix / ref["druid"] if ref is not None else np.nan,
               "druid_S_Jy": float(cat["flux"].sum()), "n_druid": len(cat)}
        pb = (pybdsf_catalogues or {}).get(src)
        if pb is not None:
            row["pybdsf_S_Jy"] = float(pb["flux"].sum())
            row["n_pybdsf"] = len(pb)
        pf = (profound_catalogues or {}).get(src)
        if pf is not None:
            row["profound_pixel_sum"] = float(pf["flux"].sum())
            if beams and src in beams:
                row["profound_S_Jy"] = float(pf["flux"].sum()) / beams[src]
            row["n_profound"] = len(pf)
        if ref is not None:
            row["paper_pybdsf"] = ref["pybdsf"]
            row["paper_profound"] = ref["profound"]
        rows.append(row)
    return pd.DataFrame(rows)


def write(table: pd.DataFrame, out_dir, title: str, notes: str = ""):
    """Save as paper_comparison.csv and a readable paper_comparison.md."""
    table.to_csv(out_dir / "paper_comparison.csv", index=False)
    md = [f"# {title}", ""]
    if notes:
        md += [notes, ""]
    md.append(table.to_markdown(index=False, floatfmt=".3g") if _has_tabulate() else table.to_string(index=False))
    (out_dir / "paper_comparison.md").write_text("\n".join(md) + "\n")
    return "\n".join(md)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
