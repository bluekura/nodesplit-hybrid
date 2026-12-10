#!/usr/bin/env python3
"""
Recompute label NMI and paper-node granularity from the original .clu files
behind Figure 4, using the current label loader.

If the recomputed NMI matches the value in 20250602_NEW_Granularity.tsv, the
labels are unchanged and the gap to the rerun comes from the partitions
(Leiden/igraph versions). If it matches the rerun level, the labels or the
evaluation changed.

Usage
-----
    python -u old_clu_nmi.py --clu-dir ./Cluster_out \\
        --table ./MAG_L2_Similarity/20250602_NEW_Granularity.tsv
"""
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd
import clusim.sim as sim
from clusim.clustering import Clustering

sys.path.insert(0, ".")
from rerun_leiden_joi import calc_granularity_papers, load_paperfielddict  # noqa: E402

CASES = [  # (NetworkType, field, LayerRatio string as in the table)
    ("NS-BC-CC-DC-Hybrid-T2", "Sociology",
     "[0, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333]"),
    ("NS-BC-CC-DC-Hybrid-T1", "Sociology",
     "[0.3333333333333333, 0.3333333333333333, 0.3333333333333333]"),
    ("DC-T1", "Sociology", None),
    ("NS-BC-CC-DC-Hybrid-T2", "Computer science",
     "[0, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333]"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out")
    ap.add_argument("--table",
                    default="./MAG_L2_Similarity/20250602_NEW_Granularity.tsv")
    ap.add_argument("--gammas", nargs="*", type=float, default=[2.0, 4.0, 8.0])
    args = ap.parse_args()

    tab = pd.read_csv(args.table, sep="\t").drop_duplicates()
    tab["ResParm"] = tab["ResParm"].round(2)
    print("loading L2 labels ...", flush=True)
    pfd = load_paperfielddict()

    for net, field, lr in CASES:
        rows = tab[(tab.NetworkType == net) & (tab.L0FOS == field)]
        if lr is not None:
            rows = rows[rows.LayerRatio == lr]
        for g in args.gammas:
            r = rows[rows.ResParm == round(g, 2)]
            if r.empty:
                print(f"{net} {field} gamma={g}: not in table")
                continue
            r = r.iloc[0]
            layers = [float(x) for x in ast.literal_eval(r.LayerRatio)]
            fname = (f"{net}_{field}_r_"
                     + "_".join(format(x, ".2f") for x in layers)
                     + f"_{format(r.ResParm, '.2f')}.clu")
            path = os.path.join(args.clu_dir, fname)
            if not os.path.exists(path):
                print(f"{net} {field} gamma={g}: missing {fname}")
                continue
            clu = pd.read_csv(path, sep="\t", header=None,
                              names=["pid", "cid"])
            elm2clu = dict(zip(clu.pid.tolist(), clu.cid.tolist()))
            common = [p for p in elm2clu if p in pfd]
            dict1 = {i: pfd[p] for i, p in enumerate(common)}
            dict2 = {i: [elm2clu[p]] for i, p in enumerate(common)}
            nmi = sim.nmi(Clustering(elm2clu_dict=dict1),
                          Clustering(elm2clu_dict=dict2))
            gran = calc_granularity_papers(
                clu.cid.value_counts().tolist())
            print(f"{net} {field} gamma={g}: papers={len(elm2clu):,} "
                  f"evaluated={len(common):,} | recomputed NMI={nmi:.4f} "
                  f"G={gran:.3e} | table NMI={r.L2NMI:.4f} "
                  f"new_gran={r.new_gran:.3e}", flush=True)


if __name__ == "__main__":
    main()
