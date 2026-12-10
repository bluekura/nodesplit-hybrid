#!/usr/bin/env python3
"""
SIGN re-run for the JOI revision.

Why this replaces the original run
----------------------------------
The previous version used a one-hot of the node type (name % 10) as the initial
feature. In DC-only mode the only connected nodes of DC-T1 are clustering nodes,
so every row of X was the same vector e_0; the DC-T1 propagation matrix is
exactly row-stochastic (row sums differ from 1 by <7e-16), hence A^k X = X and
every paper received an identical embedding. Measured across all six fields at
hops 2/4/6/8, the clustering-node embedding std stayed at 1.8e-15 to 3.9e-15,
i.e. k-means was separating floating-point noise. DC-T2 escaped only because its
pseudo-nodes add a second active feature dimension and are not row-stochastic
(std 0.33 to 2.56, rank rising by one per hop).

Changes:
  * random initial features, the same dimension for both methods, so the
    embeddings are comparable and diffusion carries structural signal only
  * several feature seeds, to show the choice of draw does not decide the result
  * hop pairing: DC-T2 routes each citation through a pseudo-node, so 2k hops
    there cover the same k citation steps as k hops in DC-T1. Both hop counts
    are swept so the comparison can be made either at matched hops or at matched
    effective reach (reviewer 2, point 8)
  * every run records feat_dim, seed, hop count, k, node and edge counts, and
    timings, which is what point 8 asks be reported

Usage
-----
    python run_sign_joi.py --fields Sociology "Computer science"
    python run_sign_joi.py --check-only            # degeneracy check, no k-means
"""

import argparse
import csv
import gc
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

# ---------------------------------------------------------------------------
FOS_DATAFILE = "./MAG_dataset/advanced/FieldsOfStudy.txt"
REFERENCE_FILE = "./fastnvme01//MAG_ALLReferenceL0FieldMerged.tsv"
REFERENCE_NROWS = 956198971

DEFAULT_FOS = [144024400, 41008148, 162324750, 192562407, 33923547, 121332964]
OUT_DIR = "./Cluster_out_JOI_R1_SIGN"
RESULT_TSV = "./results_JOI_R1_sign.tsv"

FEAT_DIM = 64
SEEDS = [0, 1, 2]
HOPS = [2, 4, 6, 8]
N_CLUSTERS = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000]

CONFIGS = [("DC-T1", [1, 0, 0]), ("DC-T2", [0, 0, 0, 1])]


def load_fos_names():
    df = pd.read_csv(FOS_DATAFILE, sep="\t", header=None,
                     usecols=[0, 3, 5, 6], quoting=csv.QUOTE_NONE)
    df.columns = ["FieldofStudyId", "FosName", "FosLevel", "PaperCount"]
    return df[df["FosLevel"] == 0].set_index("FieldofStudyId")["FosName"].to_dict()


def load_field_edges(target_fos):
    wanted = {str(f) for f in target_fos}
    d = defaultdict(list)
    with open(REFERENCE_FILE) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for n, row in enumerate(rd):
            if row[1] == row[3] and row[1] in wanted:
                d[int(row[1])].append((int(row[0]), int(row[2])))
            if n % 100_000_000 == 0:
                print(f"    ... {n:,} / {REFERENCE_NROWS:,}", flush=True)
    return d


# ===========================================================================
# graph builders: edge lists identical to the notebook, features replaced
# ===========================================================================
def build_edges(raw_edgelist, net_type, r_layers):
    if net_type == "DC-T2":
        sumw = defaultdict(lambda: [0] * 4)
        raw, node_set = [], set()
        k = 0
        for a, b in raw_edgelist:
            cn_citing, cn_cited = a * 10, b * 10
            citing_n, cited_n = a * 10 + 1, b * 10 + 2
            pseudo = k * 10 + 3
            k += 1
            raw.append((cn_cited, citing_n, 1))
            sumw[cn_cited][1] += 1
            raw.append((cn_citing, cited_n, 2))
            sumw[cn_citing][2] += 1
            raw.append((cn_citing, pseudo, 3))
            raw.append((cn_cited, pseudo, 3))
            sumw[cn_citing][3] += 1
            sumw[cn_cited][3] += 1
            node_set.update([cn_citing, cn_cited, citing_n, cited_n, pseudo])
        n_types = 4
    else:
        sumw = defaultdict(lambda: [0] * 3)
        raw, node_set = [], set()
        for a, b in raw_edgelist:
            cn_citing, cn_cited = a * 10, b * 10
            citing_n, cited_n = a * 10 + 1, b * 10 + 2
            raw.append((cn_cited, citing_n, 1))
            sumw[cn_cited][1] += 1
            raw.append((cn_citing, cited_n, 2))
            sumw[cn_citing][2] += 1
            raw.append((cn_citing, cn_cited, 0))
            sumw[cn_cited][0] += 1
            sumw[cn_citing][0] += 1
            node_set.update([cn_citing, cn_cited, citing_n, cited_n])
        n_types = 3

    # Edge weighting reproduces the notebook exactly: the forward edge is
    # normalised by the source's layer strength, and the reverse edge by the
    # destination's for the DC layer (giving w_ij != w_ji, as stated in the
    # manuscript) and symmetrically for the others.
    src, dst, w = [], [], []
    for s_, d_, layer in raw:
        tot = sumw[s_][layer]
        if tot == 0 or r_layers[layer] == 0:
            continue
        w_fwd = r_layers[layer] / tot
        src.append(s_); dst.append(d_); w.append(w_fwd)
        if layer == 0:
            rev = sumw[d_][layer]
            w_rev = r_layers[layer] / rev if rev > 0 else w_fwd
        else:
            w_rev = w_fwd
        src.append(d_); dst.append(s_); w.append(w_rev)
        node_set.add(d_)
    return src, dst, w, node_set, n_types


def build_data(src, dst, w, node_set, feat_dim, seed):
    import torch
    from torch_geometric.data import Data

    node2idx = {n: i for i, n in enumerate(sorted(node_set))}
    idx2node = {i: n for n, i in node2idx.items()}
    N = len(node2idx)

    edge_index = torch.tensor([[node2idx[s] for s in src],
                               [node2idx[d] for d in dst]], dtype=torch.long)
    edge_weight = torch.tensor(w, dtype=torch.float)

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, feat_dim, generator=g)
    x = x / (x.norm(dim=1, keepdim=True) + 1e-8)

    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight,
                num_nodes=N), idx2node


def sign_embed(data, n_hops, device):
    """
    A^0 X ... A^n_hops X, concatenated.

    The concatenation happens on CPU: on the larger DC-T2 graphs the stacked
    tensor is over 10 GB, and building it on the GPU needs that much again for
    the copy, which overflows a 24 GB card. Each hop is moved across as it is
    produced, so GPU peak stays at the size of a single hop.
    """
    import torch
    from torch_geometric.transforms import SIGN
    d = data.clone().to(device)
    d = SIGN(n_hops)(d)
    xs = [d.x.cpu()]
    for i in range(1, n_hops + 1):
        key = f"x{i}"
        xs.append(d[key].cpu())
        d[key] = None
    emb = torch.cat(xs, dim=-1)
    del d, xs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return emb


def kmeans_clusters(emb, idx2node, n_clusters, seed=42, n_iter=20):
    import faiss
    idx = [i for i, n in idx2node.items() if n % 10 == 0]
    pids = [idx2node[i] // 10 for i in idx]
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
    return {p: int(l) for p, l in zip(pids, labels.flatten())}


def embedding_std(emb, idx2node):
    idx = [i for i, n in idx2node.items() if n % 10 == 0]
    E = emb[idx]
    return float(E.std(dim=0).max()), float(E.std(dim=0).mean())


def save_clu(d, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for p, c in d.items():
            f.write(f"{p}\t{c}\n")


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--hops", nargs="*", type=int, default=HOPS)
    ap.add_argument("--clusters", nargs="*", type=int, default=N_CLUSTERS)
    ap.add_argument("--feat-dim", type=int, default=FEAT_DIM)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default=RESULT_TSV)
    ap.add_argument("--check-only", action="store_true",
                    help="report embedding spread and stop, no k-means")
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}", flush=True)

    configs = CONFIGS
    if args.configs:
        want = set(args.configs)
        configs = [c for c in CONFIGS if c[0] in want]

    fos_names = load_fos_names()
    target = list(DEFAULT_FOS)
    if args.fields:
        name2id = {v: k for k, v in fos_names.items()}
        bad = [f for f in args.fields if f not in name2id]
        if bad:
            sys.exit(f"unknown field(s): {bad}")
        target = [name2id[f] for f in args.fields]

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    for f in target:
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]

        for net_type, r_layers in configs:
            t0 = time.time()
            src, dst, w, node_set, n_types = build_edges(edges, net_type, r_layers)
            build_s = time.time() - t0
            print(f"\n[{field}] {net_type}: {len(node_set):,} nodes, "
                  f"{len(src):,} directed edges (build {build_s:.0f}s)",
                  flush=True)

            for seed in args.seeds:
                t0 = time.time()
                data, idx2node = build_data(src, dst, w, node_set,
                                            args.feat_dim, seed)
                feat_s = time.time() - t0

                for n_hops in args.hops:
                    t0 = time.time()
                    emb = sign_embed(data, n_hops, device)
                    emb_s = time.time() - t0
                    std_max, std_mean = embedding_std(emb, idx2node)
                    flag = "  <-- DEGENERATE" if std_max < 1e-10 else ""
                    print(f"  seed={seed} hop={n_hops}: dim={emb.shape[1]} "
                          f"std_max={std_max:.3e} std_mean={std_mean:.3e} "
                          f"({emb_s:.0f}s){flag}", flush=True)

                    if args.check_only:
                        del emb
                        gc.collect()
                        continue

                    for k in args.clusters:
                        t0 = time.time()
                        clu = kmeans_clusters(emb, idx2node, k)
                        km_s = time.time() - t0
                        r_str = "_".join(format(x, ".2f") for x in r_layers)
                        fn = (f"SIGN_{net_type}_{field}_r_{r_str}"
                              f"_hop{n_hops}_k{k}_fd{args.feat_dim}"
                              f"_s{seed}.clu")
                        save_clu(clu, os.path.join(args.out_dir, fn))
                        rows.append({
                            "net_type": net_type, "field_name": field,
                            "feature": "random", "feat_dim": args.feat_dim,
                            "feat_seed": seed, "n_hops": n_hops,
                            "n_clusters_req": k, "n_clusters": len(set(clu.values())),
                            "n_papers": len(clu),
                            "emb_dim": int(emb.shape[1]),
                            "emb_std_max": std_max, "emb_std_mean": std_mean,
                            "n_nodes": len(node_set), "n_edges": len(src),
                            "build_s": build_s, "feat_s": feat_s,
                            "embed_s": emb_s, "kmeans_s": km_s,
                        })
                        del clu
                    pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
                    del emb
                    gc.collect()

                del data, idx2node
                gc.collect()

            del src, dst, w, node_set
            gc.collect()

        field_edges[fos] = None
        gc.collect()

    if rows:
        pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
        print(f"\nwrote {args.result}")


if __name__ == "__main__":
    main()