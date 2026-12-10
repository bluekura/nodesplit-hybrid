#!/usr/bin/env python3
"""
SIGN with pseudo-nodes included in the clustering step.

Why
---
In the Leiden pipeline the pseudo-nodes take part in the optimisation: they are
assigned to communities, and that assignment is what the attachment analysis
measures (a pseudo-node joins the endpoint whose half-edge is thicker, in >99.7%
of cross-community citations). In run_sign_joi.py they only carry diffusion;
k-means is run on the clustering nodes alone, so whatever the pseudo-nodes do to
the partition in Leiden has no counterpart there. Measured that way DC-T2 loses
to DC-T1 by 0.001-0.0025 NMI across five of six fields.

This variant clusters papers and pseudo-nodes together and then reports only the
papers, which is the arrangement Leiden actually uses. Two things to watch:

  * pseudo-nodes outnumber papers heavily (Physics: 49.9M nodes for 3.8M
    papers), so the centroids are placed mostly by them. --k-scale controls
    whether k is interpreted against the paper count (scale) or used as given.
  * a cluster may end up with no papers at all; those are dropped from the .clu
    file, so the realised number of paper clusters is reported alongside k.

Output file names carry `_incl` so they do not collide with the original runs.

Usage
-----
    python run_sign_pseudo.py --feat-dim 16 --fields Sociology
    python run_sign_pseudo.py --fields Sociology --kmeans-seeds 0 1 2
"""

import argparse
import csv
import gc
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from run_sign_joi import (  # noqa: E402
    CONFIGS, DEFAULT_FOS, build_data, build_edges,
    load_field_edges, load_fos_names,
)
# the low-memory propagation: torch_geometric's SIGN keeps every hop on the GPU
# until it returns, which overflows 24 GB on Physics DC-T2 (49.9M nodes)
from run_sign_joi_lowmem import sign_embed  # noqa: E402

OUT_DIR = "./Cluster_out_JOI_R1_SIGN_INCL"
RESULT_TSV = "./results_JOI_R1_sign_incl.tsv"

FEAT_DIM = 16
SEEDS = [0]
HOPS = [2, 4, 6, 8]
N_CLUSTERS = [250, 500, 1000, 2000, 4000, 8000, 16000]


def kmeans_mixed(emb, idx2node, n_clusters, include_pseudo,
                 seed=42, n_iter=20):
    """
    Cluster the selected node types, return the assignment of papers only.

    include_pseudo=False reproduces run_sign_joi.py (papers only).
    include_pseudo=True adds the DC pseudo-nodes (type 3), matching how Leiden
    treats them; the citing and cited layers stay out either way, since they are
    absent from the DC-only graphs anyway.
    """
    import faiss

    if include_pseudo:
        idx = [i for i, n in idx2node.items() if n % 10 in (0, 3)]
    else:
        idx = [i for i, n in idx2node.items() if n % 10 == 0]
    names = np.array([idx2node[i] for i in idx], dtype=np.int64)

    X = emb[idx].numpy().astype(np.float32)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    k = min(n_clusters, len(idx))
    d = X.shape[1]
    res = faiss.StandardGpuResources()
    km = faiss.Clustering(d, k)
    km.niter, km.seed, km.verbose = n_iter, seed, False
    index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(d))
    km.train(X, index)
    _, labels = index.search(X, 1)
    labels = labels.flatten()

    is_paper = (names % 10) == 0
    clu = {int(n) // 10: int(l)
           for n, l in zip(names[is_paper], labels[is_paper])}
    return clu, int(is_paper.sum()), int(len(idx))


def save_clu(d, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for p, c in d.items():
            f.write(f"{p}\t{c}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=["Sociology"])
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS,
                    help="feature seeds")
    ap.add_argument("--kmeans-seeds", nargs="*", type=int, default=[42],
                    help="k-means initialisations; the original runs fixed "
                         "this at 42, so its contribution to the spread was "
                         "never measured")
    ap.add_argument("--hops", nargs="*", type=int, default=HOPS)
    ap.add_argument("--clusters", nargs="*", type=int, default=N_CLUSTERS)
    ap.add_argument("--feat-dim", type=int, default=FEAT_DIM)
    ap.add_argument("--k-scale", type=float, default=1.0,
                    help="multiply k by this when pseudo-nodes are included, "
                         "so the number of centroids can be matched either to "
                         "the paper count (1.0) or to the clustered set")
    ap.add_argument("--both", action="store_true",
                    help="also run the papers-only variant for direct contrast")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default=RESULT_TSV)
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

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

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    for f in target:
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,}", flush=True)

    modes = [True, False] if args.both else [True]
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]

        for net_type, r_layers in configs:
            t0 = time.time()
            src, dst, w, node_set, _ = build_edges(edges, net_type, r_layers)
            n_pseudo = sum(1 for n in node_set if n % 10 == 3)
            n_paper = sum(1 for n in node_set if n % 10 == 0)
            print(f"\n[{field}] {net_type}: {len(node_set):,} nodes "
                  f"({n_paper:,} papers, {n_pseudo:,} pseudo), "
                  f"{len(src):,} edges ({time.time()-t0:.0f}s)", flush=True)

            for seed in args.seeds:
                data, idx2node = build_data(src, dst, w, node_set,
                                            args.feat_dim, seed)
                for n_hops in args.hops:
                    t0 = time.time()
                    emb = sign_embed(data, n_hops, device)
                    emb_s = time.time() - t0

                    for incl in modes:
                        for kseed in args.kmeans_seeds:
                            for k in args.clusters:
                                kk = int(k * args.k_scale) if incl else k
                                t0 = time.time()
                                clu, n_p, n_tot = kmeans_mixed(
                                    emb, idx2node, kk, incl, seed=kseed)
                                km_s = time.time() - t0
                                tag = "incl" if incl else "papers"
                                fn = (f"SIGN_{net_type}_{field}_{tag}"
                                      f"_hop{n_hops}_k{k}_fd{args.feat_dim}"
                                      f"_s{seed}_ks{kseed}.clu")
                                save_clu(clu, os.path.join(args.out_dir, fn))
                                rows.append({
                                    "net_type": net_type, "field_name": field,
                                    "cluster_set": tag,
                                    "n_hops": n_hops, "n_clusters_req": k,
                                    "k_used": kk,
                                    "n_clusters_realised": len(set(clu.values())),
                                    "n_papers": n_p, "n_clustered": n_tot,
                                    "n_pseudo": n_pseudo,
                                    "feat_dim": args.feat_dim,
                                    "feat_seed": seed, "kmeans_seed": kseed,
                                    "embed_s": emb_s, "kmeans_s": km_s,
                                })
                                print(f"  seed={seed} ks={kseed} hop={n_hops} "
                                      f"{tag:<6} k={k:>6} -> clustered "
                                      f"{n_tot:>9,}, paper clusters "
                                      f"{len(set(clu.values())):>7,} "
                                      f"({km_s:.0f}s)", flush=True)
                                del clu
                            pd.DataFrame(rows).to_csv(args.result, sep="\t",
                                                      index=False)
                    del emb
                    gc.collect()
                del data, idx2node
                gc.collect()
            del src, dst, w, node_set
            gc.collect()
        field_edges[fos] = None
        gc.collect()

    pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
    print(f"\nwrote {args.result}")
    print(f"score with:  python score_sign_par.py --clu-dir {args.out_dir}")


if __name__ == "__main__":
    main()
