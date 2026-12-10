#!/usr/bin/env python3
"""
Score the SIGN partitions: NMI and granularity from the .clu files.

run_sign_joi.py only writes partitions; this computes the evaluation, so the
two can be rerun independently. Granularity uses clustering (paper) nodes only,
matching the Leiden pipeline, and the .clu files already contain nothing else.

Two comparisons are printed:

  matched hops     DC-T1 hop h against DC-T2 hop h
  matched reach    DC-T1 hop h against DC-T2 hop 2h, since DC-T2 routes each
                   citation through a pseudo-node and so needs two hops per
                   citation step (reviewer 2, point 8)

Neither is exact: SIGN concatenates A^0 X ... A^k X, so a k-hop embedding also
carries every shorter range, and the two methods end up with different feature
dimensions at matched reach. Both are reported rather than picking one.

Usage
-----
    python score_sign.py --clu-dir ./Cluster_out_JOI_R1_SIGN \\
        --labels ./fastnvme01//MAG_PaperFieldL2_MAX.txt
"""

import argparse
import csv
import gc
import glob
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from clusim.clustering import Clustering
import clusim.sim as sim

PATTERN = re.compile(
    r"SIGN_(?P<net>DC-T[12])_(?P<field>.+?)_r_.+?_hop(?P<hop>\d+)"
    r"_k(?P<k>\d+)_fd(?P<fd>\d+)_s(?P<seed>\d+)\.clu$")


def load_mag_labels(path):
    d = defaultdict(list)
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for row in rd:
            d[int(row[0])].append(int(row[3]))
    return d


def load_scimago_labels(path, seed=0):
    import random
    raw = defaultdict(list)
    with open(path) as f:
        head = f.readline()
        if not head.lower().startswith("paperid"):
            a, b = head.split("\t")
            raw[int(a)].append(int(b))
        for line in f:
            a, b = line.split("\t")
            raw[int(a)].append(int(b))
    rng = random.Random(seed)
    return {k: [rng.choice(v)] for k, v in raw.items()}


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
    return float(s.sum() / (s.astype(float) ** 2).sum()), len(s)


def matched_summary(df, label, pair_hops):
    """pair_hops: (t1_hop, t2_hop) pairs to compare."""
    print(f"\n=== {label} ===", flush=True)
    print(f"{'field':>18} {'T1 hop':>7} {'T2 hop':>7} {'seed':>5} "
          f"{'dNMI':>9} {'rel%':>7} {'T2 wins':>8} {'overlap G':>22}")
    out = []
    for field in sorted(df.field_name.unique()):
        for h1, h2 in pair_hops:
            for seed in sorted(df.feat_seed.unique()):
                a = df[(df.field_name == field) & (df.net_type == "DC-T1")
                       & (df.n_hops == h1) & (df.feat_seed == seed)]
                b = df[(df.field_name == field) & (df.net_type == "DC-T2")
                       & (df.n_hops == h2) & (df.feat_seed == seed)]
                if len(a) < 2 or len(b) < 2:
                    continue
                a = a.sort_values("granularity")
                b = b.sort_values("granularity")
                lo = max(a.granularity.min(), b.granularity.min())
                hi = min(a.granularity.max(), b.granularity.max())
                if not (hi > lo):
                    continue
                grid = np.exp(np.linspace(np.log(lo), np.log(hi), 40))
                i1 = np.interp(grid, a.granularity, a.nmi)
                i2 = np.interp(grid, b.granularity, b.nmi)
                d = i2 - i1
                print(f"{field:>18} {h1:>7} {h2:>7} {seed:>5} "
                      f"{d.mean():>+9.4f} {100*(d/i1).mean():>6.1f}% "
                      f"{100*(d>0).mean():>7.0f}% "
                      f"[{lo:.2e},{hi:.2e}]".rjust(22), flush=True)
                out.append({"comparison": label, "field": field,
                            "t1_hop": h1, "t2_hop": h2, "seed": seed,
                            "mean_dNMI": d.mean(),
                            "rel_pct": 100 * (d / i1).mean(),
                            "frac_T2_wins": float((d > 0).mean()),
                            "overlap_lo": lo, "overlap_hi": hi})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1_SIGN")
    ap.add_argument("--labels", default="./fastnvme01//MAG_PaperFieldL2_MAX.txt")
    ap.add_argument("--label-kind", choices=["mag", "scimago"], default="mag")
    ap.add_argument("--scimago-seed", type=int, default=0)
    ap.add_argument("--out", default="./results_JOI_R1_sign_nmi.tsv")
    ap.add_argument("--summary-out", default="./results_JOI_R1_sign_summary.csv")
    args = ap.parse_args()

    print(f"loading labels ({args.label_kind}) ...", flush=True)
    if args.label_kind == "mag":
        labels = load_mag_labels(args.labels)
    else:
        labels = load_scimago_labels(args.labels, args.scimago_seed)
    label_set = set(labels)
    print(f"  {len(labels):,} labelled papers", flush=True)

    paths = sorted(glob.glob(os.path.join(args.clu_dir, "SIGN_*.clu")))
    print(f"  {len(paths):,} partition files", flush=True)
    if not paths:
        sys.exit("nothing to score")

    rows = []
    t_block = time.time()
    for n, p in enumerate(paths, 1):
        m = PATTERN.search(os.path.basename(p))
        if not m:
            print(f"  skipping unparsed name: {os.path.basename(p)}", flush=True)
            continue
        clu = read_clu(p)
        gran, n_clusters = granularity_papers(clu)
        common = label_set & set(clu)
        d1 = {i: labels[v] for i, v in enumerate(common)}
        d2 = {i: [clu[v]] for i, v in enumerate(common)}
        nmi = sim.nmi(Clustering(elm2clu_dict=d1), Clustering(elm2clu_dict=d2))
        rows.append({
            "net_type": m["net"], "field_name": m["field"],
            "n_hops": int(m["hop"]), "n_clusters_req": int(m["k"]),
            "feat_dim": int(m["fd"]), "feat_seed": int(m["seed"]),
            "granularity": gran, "nmi": nmi,
            "n_clusters": n_clusters, "n_papers": len(clu),
            "n_evaluated": len(common),
        })
        del clu, d1, d2
        if n % 50 == 0:
            print(f"  {n:,}/{len(paths):,} ({time.time()-t_block:.0f}s)",
                  flush=True)
            pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out}  ({len(df):,} rows)", flush=True)

    hops = sorted(df.n_hops.unique())
    summary = []
    summary += matched_summary(df, "matched hops", [(h, h) for h in hops])
    summary += matched_summary(
        df, "matched effective reach (T2 = 2x T1 hops)",
        [(h, 2 * h) for h in hops if 2 * h in hops])
    if summary:
        pd.DataFrame(summary).to_csv(args.summary_out, index=False)
        print(f"\nwrote {args.summary_out}")


if __name__ == "__main__":
    main()
