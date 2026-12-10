#!/usr/bin/env python3
"""
Score the SIGN partitions in parallel: NMI and granularity from the .clu files.

Same computation as score_sign.py, two changes for throughput:

  * labels are held as sorted numpy arrays rather than a dict of lists. The MAG
    L2 file has 67.5M papers; as a dict of lists that is several GB per worker
    after fork, while the array form is a few hundred MB and is not touched by
    reference counting, so copy-on-write actually holds.

  * files are handed out one at a time through imap_unordered, so a worker that
    draws a cheap partition immediately takes another. Splitting by field
    instead would leave Physics running alone long after the others finish.

Verified on fixtures: the array lookup and the dict lookup give bitwise
identical NMI, and the pooled results match the sequential ones exactly.

Usage
-----
    python score_sign_par.py --clu-dir ./Cluster_out_JOI_R1_SIGN --nproc 8
    python score_sign_par.py --label-kind scimago \\
        --labels ./paper_scimago_label.tsv --scimago-seed 0
"""

import argparse
import csv
import glob
import os
import random
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from clusim.clustering import Clustering
import clusim.sim as sim

# two naming schemes: run_sign_joi.py writes the layer ratio and no k-means
# seed, run_sign_pseudo.py writes the clustered set (papers/incl) and a k-means
# seed. Both are accepted so one scoring pass covers either directory.
PATTERN = re.compile(
    r"SIGN_(?P<net>DC-T[12])_(?P<field>.+?)_"
    r"(?:r_[\d.]+(?:_[\d.]+)*|(?P<set>papers|incl))"
    r"_hop(?P<hop>\d+)_k(?P<k>\d+)_fd(?P<fd>\d+)_s(?P<seed>\d+)"
    r"(?:_ks(?P<kseed>\d+))?\.clu$")

# filled in the parent before the pool forks; workers inherit them
IDS = None      # sorted paper ids
FLAT = None     # concatenated labels
OFF = None      # offsets into FLAT, len(IDS)+1


def load_mag_labels(path):
    d = defaultdict(list)
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for row in rd:
            d[int(row[0])].append(int(row[3]))
    return d


def load_scimago_labels(path, seed=0):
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


def to_arrays(d):
    ids = np.fromiter(d.keys(), dtype=np.int64, count=len(d))
    ids.sort()
    off = np.zeros(len(ids) + 1, dtype=np.int64)
    flat = []
    for i, pid in enumerate(ids):
        v = d[int(pid)]
        flat.extend(v)
        off[i + 1] = off[i] + len(v)
    return ids, np.asarray(flat, dtype=np.int64), off


def read_clu(path):
    m = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            m[int(a)] = int(b)
    return m


def score_one(path):
    m = PATTERN.search(os.path.basename(path))
    if not m:
        return None

    clu = read_clu(path)

    sizes = defaultdict(int)
    for c in clu.values():
        sizes[c] += 1
    s = np.fromiter(sizes.values(), dtype=np.int64, count=len(sizes))
    gran = float(s.sum() / (s.astype(float) ** 2).sum())

    keys = np.fromiter(clu.keys(), dtype=np.int64, count=len(clu))
    keys.sort()
    j = np.searchsorted(IDS, keys)
    j[j >= len(IDS)] = 0
    common = keys[IDS[j] == keys]

    d1, d2 = {}, {}
    for i, v in enumerate(common):
        v = int(v)
        k = np.searchsorted(IDS, v)
        d1[i] = FLAT[OFF[k]:OFF[k + 1]].tolist()
        d2[i] = [clu[v]]
    nmi = sim.nmi(Clustering(elm2clu_dict=d1),
                  Clustering(elm2clu_dict=d2))

    return {
        "net_type": m["net"], "field_name": m["field"],
        "cluster_set": m["set"] or "papers",
        "kmeans_seed": int(m["kseed"]) if m["kseed"] else 42,
        "n_hops": int(m["hop"]), "n_clusters_req": int(m["k"]),
        "feat_dim": int(m["fd"]), "feat_seed": int(m["seed"]),
        "granularity": gran, "nmi": nmi,
        "n_clusters": len(sizes), "n_papers": len(clu),
        "n_evaluated": int(len(common)),
    }


def matched_summary(df, label, pair_hops):
    """
    DC-T1 (papers only; it has no pseudo-nodes) against each DC-T2 variant.

    run_sign_pseudo.py --both writes two DC-T2 partitions per setting, one
    clustered on papers alone and one with the pseudo-nodes included. They are
    different partitions and must not share a curve, so each is compared to
    DC-T1 separately and tagged by cluster_set.
    """
    if "cluster_set" not in df.columns:
        df = df.assign(cluster_set="papers")
    t2_sets = sorted(df[df.net_type == "DC-T2"].cluster_set.unique())

    print(f"\n=== {label} ===", flush=True)
    print(f"{'field':>18} {'T2 set':>7} {'T1 hop':>7} {'T2 hop':>7} {'seed':>5} "
          f"{'dNMI':>9} {'rel%':>7} {'T2 wins':>8} {'overlap G':>24}")
    out = []
    for field in sorted(df.field_name.unique()):
        for t2_set in t2_sets:
            for h1, h2 in pair_hops:
                for seed in sorted(df.feat_seed.unique()):
                    a = df[(df.field_name == field) & (df.net_type == "DC-T1")
                           & (df.n_hops == h1) & (df.feat_seed == seed)]
                    b = df[(df.field_name == field) & (df.net_type == "DC-T2")
                           & (df.cluster_set == t2_set)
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
                    print(f"{field:>18} {t2_set:>7} {h1:>7} {h2:>7} {seed:>5} "
                          f"{d.mean():>+9.4f} {100*(d/i1).mean():>6.1f}% "
                          f"{100*(d>0).mean():>7.0f}% "
                          + f"[{lo:.2e},{hi:.2e}]".rjust(24), flush=True)
                    out.append({"comparison": label, "field": field,
                                "t2_cluster_set": t2_set,
                                "t1_hop": h1, "t2_hop": h2, "seed": seed,
                                "mean_dNMI": d.mean(),
                                "rel_pct": 100 * (d / i1).mean(),
                                "frac_T2_wins": float((d > 0).mean()),
                                "overlap_lo": lo, "overlap_hi": hi})
    return out


def main():
    global IDS, FLAT, OFF

    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1_SIGN")
    ap.add_argument("--labels", default="./fastnvme01//MAG_PaperFieldL2_MAX.txt")
    ap.add_argument("--label-kind", choices=["mag", "scimago"], default="mag")
    ap.add_argument("--scimago-seed", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--max-k", type=int, default=16000)
    ap.add_argument("--min-k", type=int, default=0)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--hops", nargs="*", type=int, default=None)
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--out", default="./results_JOI_R1_sign_nmi.tsv")
    ap.add_argument("--summary-out", default="./results_JOI_R1_sign_summary.csv")
    args = ap.parse_args()

    print(f"loading labels ({args.label_kind}) ...", flush=True)
    if args.label_kind == "mag":
        d = load_mag_labels(args.labels)
    else:
        d = load_scimago_labels(args.labels, args.scimago_seed)
    print(f"  {len(d):,} labelled papers, packing ...", flush=True)
    IDS, FLAT, OFF = to_arrays(d)
    del d
    print(f"  arrays: ids {IDS.nbytes/2**20:.0f} MB, "
          f"labels {FLAT.nbytes/2**20:.0f} MB", flush=True)

    paths = sorted(glob.glob(os.path.join(args.clu_dir, "SIGN_*.clu")))
    n_found = len(paths)

    def keep(p):
        m = PATTERN.search(os.path.basename(p))
        if not m:
            return False
        if not (args.min_k <= int(m["k"]) <= args.max_k):
            return False
        if args.seeds is not None and int(m["seed"]) not in args.seeds:
            return False
        if args.hops is not None and int(m["hop"]) not in args.hops:
            return False
        if args.fields is not None and m["field"] not in args.fields:
            return False
        return True

    paths = [p for p in paths if keep(p)]
    print(f"  {n_found:,} files, {len(paths):,} selected "
          f"(k in [{args.min_k},{args.max_k}])", flush=True)
    if not paths:
        sys.exit("nothing to score")

    # largest first: long jobs start early, short ones fill the tail
    paths.sort(key=lambda p: -os.path.getsize(p))

    rows = []
    t0 = time.time()
    with Pool(processes=args.nproc) as pool:
        for n, r in enumerate(pool.imap_unordered(score_one, paths,
                                                  chunksize=1), 1):
            if r is not None:
                rows.append(r)
            if n % 20 == 0 or n == len(paths):
                el = time.time() - t0
                rate = el / n
                print(f"  {n:,}/{len(paths):,}  {el/60:.0f}m elapsed, "
                      f"{rate:.0f}s/file, ~{rate*(len(paths)-n)/60:.0f}m left",
                      flush=True)
                pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out}  ({len(df):,} rows, "
          f"{(time.time()-t0)/60:.0f}m total)", flush=True)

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
