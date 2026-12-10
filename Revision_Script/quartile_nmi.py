#!/usr/bin/env python3
"""
Quartile NMI for the JOI revision (Figure 7), recomputed on the rerun partitions.

Port of 04_NMI_TEST_BY_METADATA_CALCULATE.ipynb (cells 0-13), with the same
computation and three fixes:

  1. file names are parsed with a regex on the basename. The notebook took
     fname.split("/")[3], which only works at the old directory depth, and it
     folded "_zd1" into the layer ratio, so zd0 and zd1 partitions were not told
     apart. Here zero_drop is parsed and filtered (default: zd1 only).
  2. the top quartile includes its upper edge. The notebook used IF_PCT < 1.0 for
     every bin, which drops the paper(s) whose percentile rank is exactly 1.0.
  3. quartile membership is computed once per field and looked up by paper id,
     instead of filtering the whole citation table per file and per quartile.

Unchanged, and worth stating in the response letter (reviewer 2, minor point):
each quartile is scored by restricting the single full-network partition to the
papers in that quartile. Nothing is reclustered per quartile. Granularity is
also recomputed on that restricted set, as the notebook did.

Quartiles follow the manuscript: in-field citation count, percentile-ranked
within each L0 field (pandas rank(pct=True), ties averaged). Q4 is the lowest,
[0, 0.25); Q1 the highest, [0.75, 1.0].

Usage
-----
    python quartile_nmi.py --clu-dir ./Cluster_out_JOI_R1 --nproc 24
    python quartile_nmi.py --methods DC-T1 DC-T1-undir DC-T2
"""

import argparse
import csv
import glob
import os
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from clusim.clustering import Clustering
import clusim.sim as sim

FOS_DATAFILE = "./MAG_dataset/advanced/FieldsOfStudy.txt"
PAPER_L2_FILE = "./fastnvme01//MAG_PaperFieldL2_MAX.txt"
INFIELD_COUNTS = "./Processed_data/MAG_L0CitationCounts.tsv"

BOUNDS = [0.0, 0.25, 0.5, 0.75, 1.0]
QNAMES = ["Q4", "Q3", "Q2", "Q1"]          # manuscript convention: Q4 = least cited

PATTERN = re.compile(
    r"^(?P<net>DC-T1-undir|DC-T1|DC-T2)_(?P<field>.+?)_r_(?P<r>[\d._]+?)"
    r"_zd(?P<zd>[01])_(?P<res>[\d.]+)\.clu$")

# filled in the parent, inherited by workers through fork
PAPER_FIELD = None      # PaperId -> single L2 label (MAX confidence), as in the notebook
QUARTILE_OF = None      # PaperId -> quartile index 0..3 (within its own L0 field)


def load_fos_ids():
    df = pd.read_csv(FOS_DATAFILE, sep="\t", header=None,
                     usecols=[0, 3, 5, 6], quoting=csv.QUOTE_NONE)
    df.columns = ["FieldofStudyId", "FosName", "FosLevel", "PaperCount"]
    return df[df["FosLevel"] == 0].set_index("FosName")["FieldofStudyId"].to_dict()


def load_paperfielddict(path):
    d = {}
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for row in rd:
            d[int(row[0])] = int(row[3])   # last write wins, same as the notebook
    return d


def quartile_membership(counts_path, field_ids):
    """PaperId -> quartile index, percentiles ranked within each L0 field."""
    df = pd.read_csv(counts_path, sep="\t")
    df = df[df["L0Field"].isin(field_ids)]
    df["IF_PCT"] = df.groupby("L0Field")["InFieldCitationCounts"].rank(pct=True)
    q = np.digitize(df["IF_PCT"].values, BOUNDS[1:-1], right=False)
    # digitize puts pct in [0,.25)->0, [.25,.5)->1, [.5,.75)->2, [.75,1.0]->3;
    # the top edge 1.0 lands in bin 3, which is the fix over the notebook
    out = dict(zip(df["PaperId"].astype(np.int64).values, q.astype(np.int8)))
    sizes = Counter(out.values())
    return out, {QNAMES[k]: sizes.get(k, 0) for k in range(4)}


def nmi_subset(clu_sub):
    """Identical to get_nmi_subset in the notebook."""
    common = [p for p in clu_sub if p in PAPER_FIELD]
    d1 = {i: [clu_sub[p]] for i, p in enumerate(common)}
    d2 = {i: [PAPER_FIELD[p]] for i, p in enumerate(common)}
    return sim.nmi(Clustering(elm2clu_dict=d1), Clustering(elm2clu_dict=d2)), \
        len(common)


def granularity(clu_sub):
    s = np.fromiter(Counter(clu_sub.values()).values(), dtype=np.int64)
    return float(s.sum() / (s.astype(float) ** 2).sum())


def score_file(path):
    m = PATTERN.match(os.path.basename(path))
    if not m:
        return []
    clu = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            clu[int(a)] = int(b)

    buckets = [dict() for _ in range(4)]
    for p, c in clu.items():
        q = QUARTILE_OF.get(p)
        if q is not None:
            buckets[q][p] = c

    rows = []
    for k in range(4):
        sub = buckets[k]
        if not sub:
            continue
        nmi, n_eval = nmi_subset(sub)
        g = granularity(sub)
        rows.append({
            "net_type": m["net"], "field_name": m["field"],
            "r_layer": m["r"], "zero_drop": int(m["zd"]),
            "res": float(m["res"]),
            "quartile": QNAMES[k],
            "pct_lb": BOUNDS[k], "pct_ub": BOUNDS[k + 1],
            "nmi": nmi, "granularity": g, "nmi_per_gran": nmi / g,
            "n_papers": len(sub), "n_evaluated": n_eval,
        })
    return rows


def main():
    global PAPER_FIELD, QUARTILE_OF

    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1")
    ap.add_argument("--methods", nargs="*", default=["DC-T1", "DC-T2"],
                    help="add DC-T1-undir to show the directed/undirected "
                         "equivalence at the quartile level too")
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--zd", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--labels", default=PAPER_L2_FILE)
    ap.add_argument("--counts", default=INFIELD_COUNTS)
    ap.add_argument("--out", default="./results_JOI_R1_quartile_nmi.tsv")
    args = ap.parse_args()

    paths = []
    for p in sorted(glob.glob(os.path.join(args.clu_dir, "*.clu"))):
        m = PATTERN.match(os.path.basename(p))
        if not m or m["net"] not in args.methods or int(m["zd"]) != args.zd:
            continue
        if args.fields and m["field"] not in args.fields:
            continue
        paths.append(p)
    if not paths:
        sys.exit("no matching .clu files")
    fields = sorted({PATTERN.match(os.path.basename(p))["field"] for p in paths})
    print(f"{len(paths):,} partitions, methods {args.methods}, zd{args.zd}, "
          f"fields {fields}", flush=True)

    fos_ids = load_fos_ids()
    missing = [f for f in fields if f not in fos_ids]
    if missing:
        sys.exit(f"field names not in FieldsOfStudy: {missing}")

    print("loading L2 labels ...", flush=True)
    PAPER_FIELD = load_paperfielddict(args.labels)
    print(f"  {len(PAPER_FIELD):,} papers", flush=True)

    print("building citation quartiles ...", flush=True)
    QUARTILE_OF, sizes = quartile_membership(args.counts,
                                             [fos_ids[f] for f in fields])
    print(f"  {len(QUARTILE_OF):,} papers: {sizes}", flush=True)

    paths.sort(key=lambda p: -os.path.getsize(p))
    rows, t0 = [], time.time()
    with Pool(processes=args.nproc) as pool:
        for n, r in enumerate(pool.imap_unordered(score_file, paths,
                                                  chunksize=1), 1):
            rows += r
            if n % 25 == 0 or n == len(paths):
                el = time.time() - t0
                print(f"  {n:,}/{len(paths):,}  {el/60:.0f}m, "
                      f"~{el/n*(len(paths)-n)/60:.0f}m left", flush=True)
                pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out} ({len(df):,} rows)", flush=True)

    # matched-granularity summary per quartile, T2 against T1
    if {"DC-T1", "DC-T2"} <= set(df.net_type):
        print("\n=== DC-T2 minus DC-T1 at matched (quartile) granularity ===")
        print(f"{'field':>18} {'Q':>3} {'dNMI':>9} {'rel%':>7} {'T2 wins':>8}")
        for f in fields:
            for q in QNAMES:
                a = df[(df.field_name == f) & (df.net_type == "DC-T1")
                       & (df.quartile == q)].sort_values("granularity")
                b = df[(df.field_name == f) & (df.net_type == "DC-T2")
                       & (df.quartile == q)].sort_values("granularity")
                if len(a) < 2 or len(b) < 2:
                    continue
                lo = max(a.granularity.min(), b.granularity.min())
                hi = min(a.granularity.max(), b.granularity.max())
                if not hi > lo:
                    continue
                grid = np.exp(np.linspace(np.log(lo), np.log(hi), 50))
                i1 = np.interp(grid, a.granularity, a.nmi)
                i2 = np.interp(grid, b.granularity, b.nmi)
                d = i2 - i1
                print(f"{f:>18} {q:>3} {d.mean():>+9.4f} "
                      f"{100*(d/i1).mean():>6.1f}% {100*(d>0).mean():>7.0f}%")


if __name__ == "__main__":
    main()
