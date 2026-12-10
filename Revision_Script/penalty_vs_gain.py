#!/usr/bin/env python3
"""
Is pseudo-node attachment gain-driven on the real data too?

For a citation i -> j the pseudo-node p sits between the two clustering nodes
with half-edge weights w1 = tau/n_i and w2 = tau/n_j (tau = 1 for DC-only).
Comparing the two possible destinations,

    dQ(A) - dQ(B) = (w1 - w2)            <- gain asymmetry, gamma-independent
                    - (gamma/W') * (w1 + w2) * (S_A - S_B)   <- null-model penalty

On a 3k-node toy the penalty term was three orders of magnitude smaller than the
gain term at every gamma (ratio 0.00-0.01), so attachment was decided by
sign(w1 - w2) with 99.9% accuracy. The penalty scales as gamma * S_C / W', so it
could matter more on real graphs where communities are large. This script
measures the two terms on the actual partitions.

It needs no pseudo-node assignment: w1, w2 come from paper degrees, and S_A, S_B
come from the .clu files. Under per-node normalisation every clustering node has
strength exactly 1 and the pseudo-nodes contribute the same total again, so a
community's volume is approximated as 2 x (its paper count); --exact-volume
instead reconstructs the pseudo contribution from the edge list.

Outputs, per (field, gamma):
  frac_flip      fraction of cross-community citations where the penalty term is
                 large enough to reverse the sign of the gain term
  ratio quantiles of |penalty| / |gain|
  frac_tie       fraction with n_i == n_j (gain exactly zero, penalty decides)

Usage
-----
    python penalty_vs_gain.py --field Sociology \\
        --clu-dir ./Cluster_out_JOI_R1 --pattern 'DC-T2_Sociology_*_zd1_*.clu'
"""

import argparse
import csv
import glob
import gc
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from gcc_test import (  # noqa: E402
    DEFAULT_FOS, load_field_edges, load_fos_names,
)


def read_clu(path):
    """.clu file: PaperId \t ClusterId"""
    m = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            m[int(a)] = int(b)
    return m


def gamma_from_name(path):
    mm = re.search(r"_(\d+\.\d+)\.clu$", os.path.basename(path))
    return float(mm.group(1)) if mm else np.nan


def analyse(edges, deg, clu, gamma, field, exact_volume=False):
    # community volume
    csize = Counter(clu.values())
    if exact_volume:
        vol = defaultdict(float)
        for c, n in csize.items():
            vol[c] = float(n)                     # clustering nodes: strength 1 each
        for i, j in edges:                        # pseudo nodes, attached to the
            ci, cj = clu.get(i), clu.get(j)       # thicker side (gain rule)
            if ci is None or cj is None:
                continue
            w1, w2 = 1.0 / deg[i], 1.0 / deg[j]
            host = ci if w1 >= w2 else cj
            vol[host] += w1 + w2
    else:
        vol = {c: 2.0 * n for c, n in csize.items()}
    Wp = sum(vol.values())

    n_cross = n_same = n_tie = n_flip = 0
    ratios = []
    for i, j in edges:
        ci, cj = clu.get(i), clu.get(j)
        if ci is None or cj is None:
            continue
        if ci == cj:
            n_same += 1
            continue
        n_cross += 1
        w1, w2 = 1.0 / deg[i], 1.0 / deg[j]
        gain = w1 - w2
        pen = -(gamma / Wp) * (w1 + w2) * (vol[ci] - vol[cj])
        if gain == 0:
            n_tie += 1
            continue
        r = abs(pen) / abs(gain)
        ratios.append(r)
        if abs(pen) > abs(gain) and np.sign(gain + pen) != np.sign(gain):
            n_flip += 1

    ratios = np.asarray(ratios)
    q = np.percentile(ratios, [50, 90, 99]) if len(ratios) else [np.nan] * 3
    return {
        "field": field, "gamma": gamma,
        "n_communities": len(csize),
        "n_cross": n_cross, "n_same": n_same,
        "n_tie": n_tie, "frac_tie": n_tie / n_cross if n_cross else np.nan,
        "n_flip": n_flip, "frac_flip": n_flip / n_cross if n_cross else np.nan,
        "ratio_median": q[0], "ratio_p90": q[1], "ratio_p99": q[2],
        "ratio_mean": float(ratios.mean()) if len(ratios) else np.nan,
        "exact_volume": exact_volume,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None,
                    help="default: all six")
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1")
    ap.add_argument("--pattern", default=None,
                    help="glob inside clu-dir; default DC-T2_<field>_*_zd1_*.clu")
    ap.add_argument("--gammas", nargs="*", type=float,
                    default=[1.0, 5.0, 10.0, 20.0])
    ap.add_argument("--volume", nargs="*", default=["approx", "exact"],
                    choices=["approx", "exact"],
                    help="how a community's volume is estimated. approx: twice "
                         "its paper count, since per-node normalisation puts "
                         "strength 1 on every paper and the pseudo-nodes "
                         "contribute the same total again. exact: reconstruct "
                         "the pseudo-node contribution, attaching each to the "
                         "thicker endpoint. Both are run by default; the "
                         "second assumes the attachment rule under test, so "
                         "agreement between them shows the estimate does not "
                         "drive the conclusion.")
    ap.add_argument("--out", default="./penalty_vs_gain.csv")
    args = ap.parse_args()

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    if args.fields:
        bad = [f for f in args.fields if f not in name2id]
        if bad:
            sys.exit(f"unknown field(s): {bad}")
        target = [name2id[f] for f in args.fields]
    else:
        target = list(DEFAULT_FOS)

    print("loading citations ...", flush=True)
    field_edges = load_field_edges(target)

    rows = []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]
        deg = Counter()
        for i, j in edges:
            deg[i] += 1
            deg[j] += 1
        print(f"\n=== {field}: {len(edges):,} citations, "
              f"{len(deg):,} papers ===", flush=True)

        pattern = args.pattern or f"DC-T2_{field}_*_zd1_*.clu"
        paths = sorted(glob.glob(os.path.join(args.clu_dir, pattern)))
        if not paths:
            print(f"  no .clu files matched {pattern}", flush=True)
            field_edges[fos] = None
            continue
        by_gamma = {gamma_from_name(p): p for p in paths}

        for g in args.gammas:
            gg = g if g in by_gamma else min(by_gamma,
                                             key=lambda x: abs(x - g))
            clu = read_clu(by_gamma[gg])
            for vol_mode in args.volume:
                row = analyse(edges, deg, clu, gg, field,
                              exact_volume=(vol_mode == "exact"))
                rows.append(row)
                print(f"  gamma={gg:>5} vol={vol_mode:<6} "
                      f"comms={row['n_communities']:>8,}  "
                      f"cross={row['n_cross']:>10,}  "
                      f"|pen|/|gain| median={row['ratio_median']:.4f} "
                      f"p90={row['ratio_p90']:.4f} p99={row['ratio_p99']:.4f}  "
                      f"flip={row['frac_flip']:.4%}  tie={row['frac_tie']:.4%}",
                      flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)
            del clu
            gc.collect()

        field_edges[fos] = None
        del edges, deg
        gc.collect()

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
