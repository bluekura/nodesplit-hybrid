#!/usr/bin/env python3
"""
Recompute NMI against Scimago journal categories, reusing the existing .clu files.

Reviewer 2 point 5 asks whether the conclusion survives under an independent
classification. MAG field-of-study labels come from automated NLP; Scimago
categories come from editorial scope. No reclustering is needed: the partitions
are already on disk, only the reference labels change.

Absolute NMI will sit lower than against MAG L2, because Scimago categories are
multi-label (mean 2.48 per journal) and coarser (310 vs the L2 set). That is
expected and not the quantity under test. What is comparable is the ordering of
methods at matched granularity.

Coverage, from build_scimago_labels.ipynb:
    Mathematics 84.8%, Economics 81.6%, Sociology 78.9%,
    Materials science 74.1%, Physics 73.6%, Computer science 65.5%

Usage
-----
    python nmi_scimago.py --clu-dir ./Cluster_out_JOI_R1 \\
        --labels ./paper_scimago_label.tsv --zd 1
"""

import argparse
import glob
import gc
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from clusim.clustering import Clustering
import clusim.sim as sim

FIELDS = ["Sociology", "Computer science", "Economics",
          "Materials science", "Mathematics", "Physics"]
METHODS = ["DC-T1", "DC-T1-undir", "DC-T2"]


def load_labels(path, seeds=(0,)):
    """
    Read the (PaperId, CategoryId) rows and reduce to one label per paper, once
    per seed. Scimago journals carry 2.43 categories on average, so a paper
    inherits several; MAG L2 was likewise reduced to a single label (highest
    confidence) before computing NMI, and clusim's nmi assumes a partition.

    The draw happens here and only here: each seed's label map is fixed before
    any .clu file is opened, so every partition is scored against the same
    reference.
    """
    raw = defaultdict(list)
    with open(path) as f:
        head = f.readline()
        if not head.lower().startswith("paperid"):
            a, b = head.split("\t")
            raw[int(a)].append(int(b))
        for line in f:
            a, b = line.split("\t")
            raw[int(a)].append(int(b))

    n_multi = sum(1 for v in raw.values() if len(v) > 1)
    stats = {"n_papers": len(raw),
             "mean_labels": sum(len(v) for v in raw.values()) / len(raw),
             "frac_multi": n_multi / len(raw)}

    per_seed = {}
    for sd in seeds:
        rng = random.Random(sd)
        per_seed[sd] = {k: [rng.choice(v)] for k, v in raw.items()}
    del raw
    gc.collect()
    return per_seed, stats


def read_clu(path):
    m = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            m[int(a)] = int(b)
    return m


def granularity_papers(clu):
    sizes = defaultdict(int)
    for c in clu.values():
        sizes[c] += 1
    s = np.fromiter(sizes.values(), dtype=np.int64)
    return s.sum() / (s.astype(float) ** 2).sum(), len(s)


def gamma_from_name(path):
    mm = re.search(r"_(\d+\.\d+)\.clu$", os.path.basename(path))
    return float(mm.group(1)) if mm else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1")
    ap.add_argument("--labels", default="./paper_scimago_label.tsv")
    ap.add_argument("--zd", type=int, default=1)
    ap.add_argument("--fields", nargs="*", default=FIELDS)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2],
                    help="label draws; every .clu file is read once and scored "
                         "against each seed's reference")
    ap.add_argument("--out", default="./results_JOI_R1_scimago.tsv")
    args = ap.parse_args()

    out_path = args.out

    print(f"loading {args.labels} ...", flush=True)
    per_seed, stats = load_labels(args.labels, seeds=args.seeds)
    label_set = set(next(iter(per_seed.values())))
    print(f"  {stats['n_papers']:,} papers, {stats['mean_labels']:.2f} labels "
          f"each, {100*stats['frac_multi']:.1f}% multi-category", flush=True)
    print(f"  seeds: {args.seeds}", flush=True)

    rows = []
    for field in args.fields:
        for method in args.methods:
            pat = os.path.join(args.clu_dir,
                               f"{method}_{field}_*_zd{args.zd}_*.clu")
            paths = sorted(glob.glob(pat), key=gamma_from_name)
            if not paths:
                print(f"  no files for {method} / {field}", flush=True)
                continue
            t0 = time.time()
            for p in paths:
                clu = read_clu(p)
                gran, n_clusters = granularity_papers(clu)
                common = label_set & set(clu)
                d2 = {i: [clu[v]] for i, v in enumerate(common)}
                c2 = Clustering(elm2clu_dict=d2)
                for sd, labels in per_seed.items():
                    d1 = {i: labels[v] for i, v in enumerate(common)}
                    nmi = sim.nmi(Clustering(elm2clu_dict=d1), c2)
                    rows.append({
                        "label_set": "scimago", "seed": sd, "net_type": method,
                        "field_name": field, "zero_drop": args.zd,
                        "resolution": gamma_from_name(p),
                        "granularity": gran, "nmi": nmi,
                        "n_papers": len(clu), "n_evaluated": len(common),
                        "n_paper_clusters": n_clusters,
                    })
                    del d1
                del clu, d2, c2
            block = rows[-len(paths) * len(args.seeds):]
            ev, npap = block[-1]["n_evaluated"], block[-1]["n_papers"]
            print(f"  {field:>18} {method:<12} {len(paths):>3} partitions  "
                  f"evaluated {ev:,}/{npap:,} ({100*ev/npap:.1f}%)  "
                  f"NMI {min(r['nmi'] for r in block):.4f}"
                  f"-{max(r['nmi'] for r in block):.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(out_path, sep="\t", index=False)

    # granularity-matched summary, same procedure as the MAG L2 comparison
    print("\n=== granularity-matched, Scimago labels ===", flush=True)
    print(f"{'field':>18} {'seed':>4} {'dNMI(T2-T1)':>12} {'rel%':>7} "
          f"{'T2 wins':>8} {'|T1dir-undir|':>14}")
    for field in args.fields:
        def cur(m, sd):
            s = df[(df.field_name == field) & (df.net_type == m)
                   & (df.seed == sd)].sort_values("granularity")
            return s.granularity.values, s.nmi.values
        for sd in args.seeds:
            g1, n1 = cur("DC-T1", sd)
            g2, n2 = cur("DC-T2", sd)
            gu, nu = cur("DC-T1-undir", sd)
            if len(g1) == 0 or len(g2) == 0:
                continue
            has_u = len(gu) > 0
            lo = max(g1.min(), g2.min(), gu.min() if has_u else -np.inf)
            hi = min(g1.max(), g2.max(), gu.max() if has_u else np.inf)
            grid = np.exp(np.linspace(np.log(lo), np.log(hi), 50))
            i1 = np.interp(grid, g1, n1)
            i2 = np.interp(grid, g2, n2)
            d = i2 - i1
            du = np.abs(i1 - np.interp(grid, gu, nu)).mean() if has_u else np.nan
            print(f"{field:>18} {sd:>4} {d.mean():>+12.4f} "
                  f"{100*(d/i1).mean():>6.1f}% {100*(d>0).mean():>7.0f}% "
                  f"{du:>14.5f}")

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()