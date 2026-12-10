#!/usr/bin/env python3
"""
Cluster size distributions at matched granularity: hub bias or resolution limit?

The question
------------
Two readings of the DC-T2 advantage are still tangled. Under RB the number of
paper clusters is not monotone in gamma: on Sociology DC-T1 gives 5,592 clusters
at gamma=0.2, 962 at gamma=4.0 and 2,529 at gamma=20, i.e. at low resolution it
produces one giant blob plus debris rather than a genuinely coarse partition.
DC-T2 moves far less (37,947 / 26,289 / 29,157). So the gain might be

  (a) hub bias: with paper strength flattened to 1, low-degree papers are no
      longer pulled into whichever community holds their hub, or
  (b) resolution limit: the pseudo-nodes simply stop giant communities forming,
      which is a different failure of modularity and not about degree at all.

Granularity equalises N / sum_c S_c^2, but many size distributions share a value
of that, so matching it does not separate the two. What does separate them:

  * if (b), DC-T1 still shows a much larger top cluster and a heavier size skew
    than DC-T2 at the same granularity
  * if (a), the size distributions are comparable and what differs is which
    papers sit where, specifically whether low-degree papers land in the large
    clusters

Both are measured here, plus the size of cluster a Q4 paper ends up in, which is
also what reviewer 2 point 7 asks for ("whether low-degree papers join topically
appropriate communities instead of just larger ones").

Usage
-----
    python cluster_size_profile.py --clu-dir ./Cluster_out_JOI_R1 \\
        --tsv ./results_JOI_R1_leiden.tsv
    python cluster_size_profile.py --objective CPM \\
        --clu-dir ./Cluster_out_JOI_R1_CPM --tsv ./results_JOI_R1_cpm.tsv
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

FIELDS = ["Sociology", "Computer science", "Economics",
          "Materials science", "Mathematics", "Physics"]


def read_clu(path):
    m = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            m[int(a)] = int(b)
    return m


def gamma_from_name(path):
    mm = re.search(r"_([\d.]+(?:e[-+]\d+)?)\.clu$", os.path.basename(path))
    return float(mm.group(1)) if mm else np.nan


def clu_index(clu_dir, method, field, zd=1, objective="RB"):
    if objective == "CPM":
        pat = os.path.join(clu_dir, f"CPM_{method}_{field}_*_zd{zd}_*.clu")
    else:
        pat = os.path.join(clu_dir, f"{method}_{field}_*_zd{zd}_*.clu")
    return {gamma_from_name(p): p for p in sorted(glob.glob(pat))}


def size_profile(clu):
    sizes = np.fromiter(Counter(clu.values()).values(), dtype=np.int64)
    sizes.sort()
    sizes = sizes[::-1]
    n = sizes.sum()
    cum = np.cumsum(sizes)
    return {
        "n_papers": int(n),
        "n_clusters": int(len(sizes)),
        "granularity": float(n / (sizes.astype(float) ** 2).sum()),
        "max_size": int(sizes[0]),
        "max_frac": float(sizes[0] / n),
        "top10_frac": float(cum[min(9, len(sizes) - 1)] / n),
        "top1pct_frac": float(cum[max(0, int(0.01 * len(sizes)) - 1)] / n),
        "median_size": float(np.median(sizes)),
        "mean_size": float(sizes.mean()),
        "size_skew": float(sizes.mean() / np.median(sizes))
        if np.median(sizes) else np.nan,
        "gini": float(gini(sizes)),
        # fraction of papers sitting in clusters larger than 10x the mean
        "frac_in_big": float(sizes[sizes > 10 * sizes.mean()].sum() / n),
        "singleton_frac": float((sizes == 1).sum() / len(sizes)),
    }


def gini(x):
    x = np.sort(x.astype(float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def degree_profile(clu, deg, labels=None, quartile_cuts=None):
    """
    Where do low-degree papers end up, and is that community topically pure?

    Reports, per citation quartile: the mean size of the cluster a paper sits
    in, and (when labels are given) the share of that cluster carrying the
    paper's own label. Random placement drives the second toward the label's
    global frequency, so the two together distinguish "lands in a big cluster"
    from "lands in the right cluster".
    """
    papers = [p for p in clu if p in deg]
    if not papers:
        return []
    d = np.array([deg[p] for p in papers])
    cuts = quartile_cuts if quartile_cuts is not None else \
        np.percentile(d, [25, 50, 75])

    sizes = Counter(clu.values())
    if labels is not None:
        comm_label = defaultdict(Counter)
        for p, c in clu.items():
            for lb in labels.get(p, []):
                comm_label[c][lb] += 1
        comm_tot = {c: sum(v.values()) for c, v in comm_label.items()}

    out = []
    # Q4 is the lowest quartile, matching the manuscript's convention
    bins = [("Q4", -np.inf, cuts[0]), ("Q3", cuts[0], cuts[1]),
            ("Q2", cuts[1], cuts[2]), ("Q1", cuts[2], np.inf)]
    for name, lo, hi in bins:
        sel = [p for p, dd in zip(papers, d) if lo < dd <= hi]
        if not sel:
            continue
        csize = np.array([sizes[clu[p]] for p in sel], dtype=float)
        row = {"quartile": name, "n": len(sel),
               "deg_lo": float(lo if np.isfinite(lo) else d.min()),
               "deg_hi": float(hi if np.isfinite(hi) else d.max()),
               "mean_cluster_size": float(csize.mean()),
               "median_cluster_size": float(np.median(csize))}
        if labels is not None:
            pur = []
            for p in sel:
                c = clu[p]
                if comm_tot.get(c, 0) == 0:
                    continue
                lbs = labels.get(p, [])
                if not lbs:
                    continue
                pur.append(max(comm_label[c][lb] for lb in lbs) / comm_tot[c])
            row["purity"] = float(np.mean(pur)) if pur else np.nan
            row["n_labelled"] = len(pur)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1")
    ap.add_argument("--tsv", default="./results_JOI_R1_leiden.tsv",
                    help="used to pair partitions on granularity")
    ap.add_argument("--objective", choices=["RB", "CPM"], default="RB")
    ap.add_argument("--methods", nargs="*", default=["DC-T1", "DC-T2"])
    ap.add_argument("--fields", nargs="*", default=FIELDS)
    ap.add_argument("--zd", type=int, default=1)
    ap.add_argument("--labels", default="./fastnvme01//MAG_PaperFieldL2_MAX.txt")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--edges", default="./fastnvme01//MAG_ALLReferenceL0FieldMerged.tsv")
    ap.add_argument("--max-log-gap", type=float, default=0.05,
                    help="max |log10| difference in granularity for a pair")
    ap.add_argument("--out", default="./cluster_size_profile.csv")
    ap.add_argument("--deg-out", default="./cluster_degree_profile.csv")
    args = ap.parse_args()

    labels = None
    if not args.no_labels:
        print(f"loading labels from {args.labels} ...", flush=True)
        labels = defaultdict(list)
        with open(args.labels) as f:
            rd = csv.reader(f, delimiter="\t")
            next(rd)
            for row in rd:
                labels[int(row[0])].append(int(row[3]))
        print(f"  {len(labels):,} labelled papers", flush=True)

    from gcc_test import load_field_edges, load_fos_names
    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    target = [name2id[f] for f in args.fields if f in name2id]

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)

    tsv = pd.read_csv(args.tsv, sep="\t")
    size_rows, deg_rows = [], []

    for fos in target:
        field = fos_names[fos]
        deg = Counter()
        for i, j in field_edges[fos]:
            deg[i] += 1
            deg[j] += 1
        # quartile cuts fixed on the field, so every partition uses the same ones
        dvals = np.fromiter(deg.values(), dtype=np.int64, count=len(deg))
        cuts = np.percentile(dvals, [25, 50, 75])
        print(f"\n=== {field}: {len(deg):,} papers, "
              f"degree quartiles {cuts} ===", flush=True)

        idx = {m: clu_index(args.clu_dir, m, field, args.zd, args.objective)
               for m in args.methods}
        sub = tsv[(tsv.field_name == field)]
        if "zero_drop" in sub.columns:
            sub = sub[sub.zero_drop == args.zd]

        base, other = args.methods[0], args.methods[1]
        gb = sub[sub.net_type == base][["resolution", "granularity"]]
        go = sub[sub.net_type == other][["resolution", "granularity"]]
        if gb.empty or go.empty:
            print("  no granularity table for this field", flush=True)
            continue

        for _, rb in gb.iterrows():
            if not (go.granularity.min() <= rb.granularity <= go.granularity.max()):
                continue
            k = (go.granularity - rb.granularity).abs().idxmin()
            ro = go.loc[k]
            if abs(np.log10(ro.granularity / rb.granularity)) > args.max_log_gap:
                continue
            if rb.resolution not in idx[base] or ro.resolution not in idx[other]:
                continue

            for method, res in ((base, rb.resolution), (other, ro.resolution)):
                clu = read_clu(idx[method][res])
                prof = size_profile(clu)
                prof.update({"field": field, "method": method,
                             "objective": args.objective, "resolution": res,
                             "pair_granularity": float(rb.granularity)})
                size_rows.append(prof)

                for r in degree_profile(clu, deg, labels, cuts):
                    r.update({"field": field, "method": method,
                              "objective": args.objective, "resolution": res,
                              "pair_granularity": float(rb.granularity),
                              "granularity": prof["granularity"]})
                    deg_rows.append(r)
                del clu
                gc.collect()

            a = size_rows[-2]
            b = size_rows[-1]
            print(f"  G={rb.granularity:.2e}  "
                  f"{base}: clusters {a['n_clusters']:>7,} max {a['max_frac']:6.1%} "
                  f"gini {a['gini']:.3f}  |  "
                  f"{other}: clusters {b['n_clusters']:>7,} "
                  f"max {b['max_frac']:6.1%} gini {b['gini']:.3f}", flush=True)

            pd.DataFrame(size_rows).to_csv(args.out, index=False)
            pd.DataFrame(deg_rows).to_csv(args.deg_out, index=False)

        field_edges[fos] = None
        del deg
        gc.collect()

    pd.DataFrame(size_rows).to_csv(args.out, index=False)
    pd.DataFrame(deg_rows).to_csv(args.deg_out, index=False)

    df = pd.DataFrame(size_rows)
    if not df.empty:
        print("\n=== size profile, averaged over matched pairs ===")
        g = df.groupby(["field", "method"]).agg(
            pairs=("max_frac", "size"),
            clusters=("n_clusters", "mean"),
            max_frac=("max_frac", "mean"),
            top10=("top10_frac", "mean"),
            gini=("gini", "mean"),
            skew=("size_skew", "mean"),
            in_big=("frac_in_big", "mean"))
        print(g.to_string())

    dd = pd.DataFrame(deg_rows)
    if not dd.empty and "purity" in dd.columns:
        print("\n=== by citation quartile (Q4 = least cited) ===")
        g = dd.groupby(["field", "method", "quartile"]).agg(
            mean_cluster_size=("mean_cluster_size", "mean"),
            purity=("purity", "mean"))
        print(g.to_string())

    print(f"\nwrote {args.out} and {args.deg_out}")


if __name__ == "__main__":
    main()
