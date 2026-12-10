#!/usr/bin/env python3
"""
Score CPM partitions straight from their .clu files.

run_cpm.py writes a method's rows to the TSV only after every resolution for
that method has returned from the Pool. When a worker is killed (Economics
DC-T2: one worker reached ~400 GB at an intermediate resolution and was taken
by the OOM killer), the resolutions that did finish still have their .clu
files, but their rows never reach the TSV. This rebuilds those rows.

Same computation as run_cpm.score():
  granularity  N / sum_c S_c^2 over paper nodes (the .clu holds nothing else)
  nmi          clusim NMI against MAG L2 labels, on papers carrying a label

Not recoverable from a .clu: n_all_clusters (pseudo-nodes are not written), so
that column is left empty.

Usage
-----
    python score_cpm_clu.py --fields Economics --methods DC-T2
    python score_cpm_clu.py --merge results_JOI_R1_cpm_sociology.tsv \\
        results_JOI_R1_cpm_rest.tsv --out results_JOI_R1_cpm_all.tsv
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

PAPER_L2_FILE = "./fastnvme01//MAG_PaperFieldL2_MAX.txt"

PATTERN = re.compile(
    r"^CPM_(?P<net>DC-T1-undir|DC-T1|DC-T2)_(?P<field>.+?)_r_(?P<r>[\d._]+?)"
    r"_zd(?P<zd>[01])_(?P<res>[\d.]+e[-+]\d+)\.clu$")

IDS = FLAT = OFF = None     # label arrays, inherited by workers through fork


def load_labels(path):
    d = defaultdict(list)
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for row in rd:
            d[int(row[0])].append(int(row[3]))
    ids = np.fromiter(d.keys(), dtype=np.int64, count=len(d))
    ids.sort()
    off = np.zeros(len(ids) + 1, dtype=np.int64)
    flat = []
    for i, pid in enumerate(ids):
        v = d[int(pid)]
        flat.extend(v)
        off[i + 1] = off[i] + len(v)
    return ids, np.asarray(flat, dtype=np.int64), off


def score_one(path):
    m = PATTERN.match(os.path.basename(path))
    if not m:
        return None
    clu = {}
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            clu[int(a)] = int(b)

    sizes = Counter(clu.values())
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
    nmi = sim.nmi(Clustering(elm2clu_dict=d1), Clustering(elm2clu_dict=d2))

    return {"objective": "CPM", "net_type": m["net"], "field_name": m["field"],
            "zero_drop": int(m["zd"]), "resolution": float(m["res"]),
            "granularity": gran, "nmi": nmi,
            "n_papers": len(clu), "n_evaluated": int(len(common)),
            "n_paper_clusters": len(sizes), "n_all_clusters": np.nan,
            "source": "clu"}


def main():
    global IDS, FLAT, OFF

    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1_CPM")
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--zd", type=int, default=1)
    ap.add_argument("--labels", default=PAPER_L2_FILE)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--out", default="./results_JOI_R1_cpm_rescored.tsv")
    ap.add_argument("--merge", nargs="*", default=None,
                    help="existing run_cpm TSVs to combine with the rescored "
                         "rows; rescored rows win on (field, method, gamma)")
    args = ap.parse_args()

    paths = []
    for p in sorted(glob.glob(os.path.join(args.clu_dir, "CPM_*.clu"))):
        m = PATTERN.match(os.path.basename(p))
        if not m or int(m["zd"]) != args.zd:
            continue
        if args.fields and m["field"] not in args.fields:
            continue
        if args.methods and m["net"] not in args.methods:
            continue
        paths.append(p)
    if not paths:
        sys.exit("no matching CPM .clu files")
    print(f"{len(paths)} partitions to score", flush=True)

    print("loading labels ...", flush=True)
    IDS, FLAT, OFF = load_labels(args.labels)
    print(f"  {len(IDS):,} papers", flush=True)

    rows, t0 = [], time.time()
    paths.sort(key=lambda p: -os.path.getsize(p))
    with Pool(processes=min(args.nproc, len(paths))) as pool:
        for n, r in enumerate(pool.imap_unordered(score_one, paths,
                                                  chunksize=1), 1):
            if r:
                rows.append(r)
                print(f"  [{n}/{len(paths)}] {r['field_name']} {r['net_type']} "
                      f"gamma={r['resolution']:.3e} G={r['granularity']:.3e} "
                      f"NMI={r['nmi']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    new = pd.DataFrame(rows).sort_values(["field_name", "net_type", "resolution"])

    if args.merge:
        old = pd.concat([pd.read_csv(f, sep="\t") for f in args.merge],
                        ignore_index=True)
        if "source" not in old.columns:
            old["source"] = "run"
        key = ["field_name", "net_type", "resolution"]
        # match gammas on their printed precision, as in the file names
        for df in (old, new):
            df["_g"] = df["resolution"].map(lambda x: f"{x:.3e}")
        old = old[~old.set_index(["field_name", "net_type", "_g"]).index.isin(
            new.set_index(["field_name", "net_type", "_g"]).index)]
        new = pd.concat([old, new], ignore_index=True).drop(columns="_g")
        new = new.sort_values(key)

    new.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out} ({len(new)} rows)")
    print(new.groupby(["field_name", "net_type"]).size().to_string())


if __name__ == "__main__":
    main()
