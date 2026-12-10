#!/usr/bin/env python3
"""
Summary of Figure 4 over the shared granularity range (Section 4, JOI round 2).

Each comparison follows Section 3 of the manuscript: a logarithmically spaced
grid of 50 points on the interval of granularity that two constructions share,
NMI interpolated linearly onto it, and the mean difference and the win rate
(the fraction of grid points at which the second construction is higher)
reported. Granularity is computed over clustering (paper) nodes only
(column new_gran).

Comparisons
  BC-CC-DC T2         - BC-CC (balanced)
  BC-CC-DC T1 (bal.)  - BC-CC (balanced)
  BC-CC-DC T1 (dom.)  - BC-CC (balanced)
  BC-CC-DC T2         - BC-CC-DC T1 (bal.)

Usage
    python fig4_summary.py --data ./20250602_NEW_Granularity.tsv
"""

import argparse

import numpy as np
import pandas as pd

FIELDS = ["Sociology", "Computer science", "Economics",
          "Materials science", "Mathematics", "Physics"]

T1 = "NS-BC-CC-DC-Hybrid-T1"
T2 = "NS-BC-CC-DC-Hybrid-T2"
BCCC = "NS-BC-CC-Hybrid"
T1_BAL = "[0.3333333333333333, 0.3333333333333333, 0.3333333333333333]"
T1_DOM = "[0.1, 0.45, 0.45]"
BCCC_BAL = "[0, 0.5, 0.5]"


def curve(df):
    # NMI against log10 granularity, sorted and with repeated points removed
    g = np.log10(df["new_gran"].to_numpy())
    n = df["L2NMI"].to_numpy()
    order = np.argsort(g)
    g, n = g[order], n[order]
    g, keep = np.unique(g, return_index=True)
    return g, n[keep]


def compare(a, b, npts=50):
    # mean difference b - a and win rate of b over the shared interval
    ga, na = curve(a)
    gb, nb = curve(b)
    lo, hi = max(ga.min(), gb.min()), min(ga.max(), gb.max())
    if not hi > lo:
        return np.nan, np.nan
    grid = np.linspace(lo, hi, npts)
    d = np.interp(grid, gb, nb) - np.interp(grid, ga, na)
    return d.mean(), (d > 0).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./20250602_NEW_Granularity.tsv")
    args = ap.parse_args()

    df = pd.read_csv(args.data, sep="\t").drop_duplicates()

    def get(net, field, ratio=None):
        d = df[(df["NetworkType"] == net) & (df["L0FOS"] == field)]
        return d if ratio is None else d[d["LayerRatio"] == ratio]

    rows = []
    for f in FIELDS:
        bccc = get(BCCC, f, BCCC_BAL)
        t1b = get(T1, f, T1_BAL)
        t1d = get(T1, f, T1_DOM)
        t2 = get(T2, f)
        for name, a, b in [("T2 - BC-CC", bccc, t2),
                           ("T1 bal. - BC-CC", bccc, t1b),
                           ("T1 dom. - BC-CC", bccc, t1d),
                           ("T2 - T1 bal.", t1b, t2)]:
            d, w = compare(a, b)
            rows.append({"field": f, "comparison": name,
                         "dNMI": d, "win_rate": w})

    out = pd.DataFrame(rows)
    table = out.pivot(index="field", columns="comparison",
                      values=["dNMI", "win_rate"]).reindex(FIELDS)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
