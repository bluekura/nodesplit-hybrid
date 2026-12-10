#!/usr/bin/env python3
"""
CPM (Constant Potts Model) runs for the JOI revision.

Why: reviewer 2 point 4 asks whether the Type 2 advantage survives under an
alternative null model. RBConfiguration penalises a merge by gamma*k_i*k_j/2m,
so node degree enters directly; CPM penalises by gamma alone, with no degree
term. Since the measured attachment rule is driven by half-edge weights
(w = tau/n) rather than by the null model, CPM is the sharpest available test of
how much of the Type 2 advantage is tied to the degree-based penalty.

Note on the resolution parameter: in CPM gamma is a density threshold in the
same units as the edge weights, not a multiplier on a null model. With per-node
normalisation the weights are 1/n, mostly between 1e-3 and 1, so the RB sweep
(0.2-20) would shatter every community into singletons. Use --scan first to find
the range whose granularity overlaps the RB runs, then --gammas for the sweep.

Usage
-----
    # 1. find the useful range (a dozen resolutions, log-spaced)
    python run_cpm.py --field Sociology --scan

    # 2. sweep it
    python run_cpm.py --field Sociology --gammas 1e-5 2e-5 5e-5 ... \\
        --result ./results_JOI_R1_cpm.tsv
"""

import argparse
import csv
import gc
import os
import sys
import time
from collections import defaultdict
from functools import partial
from multiprocessing import Pool

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from clusim.clustering import Clustering
import clusim.sim as sim

sys.path.insert(0, ".")
from rerun_leiden_joi import (  # noqa: E402
    BUILDERS, PHYSICS_FOS,
    calc_granularity_papers, f_out_clusters,
    load_field_edges, load_fos_names, load_paperfielddict,
)

# label, builder, r_layers, directed
CONFIGS = [
    ("DC-T1", "DCT1", [1, 0, 0], True),
    ("DC-T2", "DCT2", [0, 0, 0, 1], False),
]

OUT_DIR = "./Cluster_out_JOI_R1_CPM"
SCAN_GAMMAS = list(np.logspace(-7, -1, 13))


def score(ig_network, header, fosname, r_layers, zd, paperfielddict,
          out_dir, save, res):
    part = leidenalg.find_partition(
        ig_network, leidenalg.CPMVertexPartition,
        resolution_parameter=res, weights="weight")

    elm2clu = {}
    paper_sizes = defaultdict(int)
    for idx, cluster in enumerate(part):
        for node in cluster:
            name = part.graph.vs[node]["name"]
            if name % 10 == 0:
                elm2clu[int(name / 10)] = idx
                paper_sizes[idx] += 1

    granularity = calc_granularity_papers(list(paper_sizes.values()))
    common = set(elm2clu) & set(paperfielddict)
    d1 = {i: paperfielddict[v] for i, v in enumerate(common)}
    d2 = {i: [elm2clu[v]] for i, v in enumerate(common)}
    nmi = sim.nmi(Clustering(elm2clu_dict=d1), Clustering(elm2clu_dict=d2))

    if save:
        r_str = "_".join(format(x, ".2f") for x in r_layers)
        fn = f"CPM_{header}_{fosname}_r_{r_str}_zd{zd}_{res:.3e}.clu"
        f_out_clusters(elm2clu, os.path.join(out_dir, fn))

    return {"objective": "CPM", "net_type": header, "field_name": fosname,
            "zero_drop": zd, "resolution": res,
            "granularity": granularity, "nmi": nmi,
            "n_papers": len(elm2clu), "n_evaluated": len(common),
            "n_paper_clusters": len(paper_sizes), "n_all_clusters": len(part)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=["Sociology"])
    ap.add_argument("--scan", action="store_true",
                    help="coarse log sweep to locate the useful gamma range")
    ap.add_argument("--gammas", nargs="*", type=float, default=None,
                    help="applies to every method unless overridden below")
    ap.add_argument("--gammas-t1", nargs="*", type=float, default=None,
                    help="resolutions for DC-T1 only")
    ap.add_argument("--gammas-t2", nargs="*", type=float, default=None,
                    help="resolutions for DC-T2 only")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--zero-drop", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default="./results_JOI_R1_cpm.tsv")
    ap.add_argument("--no-save-clu", action="store_true")
    args = ap.parse_args()

    # In CPM gamma is a density threshold in the units of the edge weights, and
    # the two constructions sit on different scales: on Sociology, DC-T1 needs
    # gamma around 1e-5 to reach the granularity DC-T2 reaches at 1e-7. Sweeping
    # one shared list therefore wastes most of the budget outside the range
    # where the curves overlap, and the low-gamma end of DC-T1 (huge, few
    # communities) is where Leiden slows to a crawl. Per-method lists keep the
    # runs inside the comparable window.
    if args.scan:
        gammas_by_method = {"DC-T1": SCAN_GAMMAS, "DC-T2": SCAN_GAMMAS}
    else:
        gammas_by_method = {
            "DC-T1": args.gammas_t1 or args.gammas,
            "DC-T2": args.gammas_t2 or args.gammas,
        }
        wanted_methods = set(args.configs) if args.configs else set(gammas_by_method)
        missing = [k for k, v in gammas_by_method.items()
                   if not v and k in wanted_methods]
        if missing:
            sys.exit(f"no resolutions given for {missing}: "
                     "use --scan, --gammas, or --gammas-t1/--gammas-t2")
    save = (not args.scan) and (not args.no_save_clu)
    if save:
        os.makedirs(args.out_dir, exist_ok=True)

    configs = CONFIGS
    if args.configs:
        want = set(args.configs)
        configs = [c for c in CONFIGS if c[0] in want]

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    bad = [f for f in args.fields if f not in name2id]
    if bad:
        sys.exit(f"unknown field(s): {bad}")
    target = [name2id[f] for f in args.fields]

    print("loading L2 labels ...", flush=True)
    pfd = load_paperfielddict()
    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    for f in target:
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,} citations",
              flush=True)

    rows = []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]
        nproc = 3 if fos == PHYSICS_FOS else args.nproc

        for label, bkey, r_layers, directed in configs:
            gammas = gammas_by_method[label]
            t0 = time.time()
            wel = BUILDERS[bkey](edges, r_layers, drop_zero=bool(args.zero_drop))
            G = ig.Graph.TupleList(wel, directed=directed, weights=True)
            G = G.connected_components(mode="weak").giant()
            del wel
            gc.collect()
            print(f"\n[{field}] {label} zd={args.zero_drop} "
                  f"gcc={G.vcount():,} edges={G.ecount():,} "
                  f"build={time.time()-t0:.0f}s nproc={nproc}", flush=True)

            func = partial(score, G, label, field, r_layers,
                           args.zero_drop, pfd, args.out_dir, save)
            t0 = time.time()
            with Pool(processes=nproc) as pool:
                res = pool.map(func, gammas)
            rows += res
            for r in sorted(res, key=lambda x: x["resolution"]):
                print(f"  gamma={r['resolution']:.3e}  "
                      f"clusters={r['n_paper_clusters']:>9,}  "
                      f"G={r['granularity']:.3e}  NMI={r['nmi']:.4f}",
                      flush=True)
            print(f"  {len(gammas)} resolutions in {time.time()-t0:.0f}s",
                  flush=True)

            pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
            del G
            gc.collect()

        field_edges[fos] = None
        gc.collect()

    pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
    print(f"\nwrote {args.result}")
    if args.scan:
        print("\nPick the gamma range whose granularity overlaps the RB runs "
              "(roughly 1e-6 to 1e-3), then rerun with --gammas.")


if __name__ == "__main__":
    main()
