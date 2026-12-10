#!/usr/bin/env python3
"""
Block-wise propagation variant of run_sign_channels.py: feature columns are
propagated in blocks of PROP_BLOCK, which gives identical results with GPU
memory independent of the feature dimension (used for Physics at 48 dimensions).

Relation channels versus the hybrid graph, with SIGN (JOI round 2, reviewer 1).

What is compared
----------------
Reviewer 1 asks for heterogeneous/relational baselines that keep DC, BC, and CC
apart instead of mixing them in one graph. Scalable heterogeneous GNNs of the
SeHGNN family pre-compute a parameter-free aggregation per metapath and then
fuse the per-metapath features; the fusion is learned from labels, which an
unsupervised setting does not have, so here the channels are concatenated.

  CC      node split, citing layer only            r = (0, 1, 0, 0)
  BC      node split, cited layer only             r = (0, 0, 1, 0)
  DC      node split, pseudo-nodes only (DC T2)    r = (0, 0, 0, 1)
  CONCAT  [a^h CC_h || b^h BC_h || t^h DC_h] per hop h   (relation channels)
  SUM     the hybrid graph BC-CC-DC T2             r = (0, a, b, t)
  RAW     the citation network itself (DC T1), hops 1..H

Two measurements
----------------
1. performance: NMI against the MAG Level 2 labels and granularity of every
   k-means partition, computed as in the Leiden pipeline (clusim NMI, paper
   nodes only), so the curves can be placed beside the Leiden results.
2. agreement between methods: NMI and ARI between partitions at equal k,
   read against the agreement of one method with itself under another
   feature seed.

Why the channels are exact
--------------------------
Features sit on paper nodes only; layer nodes and pseudo-nodes start at zero.
Every path then alternates between papers and auxiliary nodes, odd hops leave
the papers at zero, and at hop 2 the hybrid equals a^2 CC + b^2 BC + t^2 DC
exactly. This identity is checked on every run. From hop 4 the hybrid also
contains paths that cross layers; their relative size is recorded.

Propagation uses the node split weights as built, with no further degree
normalisation, as in run_sign_joi_lowmem.py. Features are keyed by paper id,
so every construction sees the same X. Hop 0 (the shared random X) is left out
of every embedding.

Usage
-----
    mkdir -p JOI_R2
    python -u run_sign_channels.py --fields Sociology \\
        2>&1 | tee JOI_R2/sign_channel_Sociology.log
"""

import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from run_sign_joi import build_edges, load_field_edges, load_fos_names  # noqa: E402

R2_DIR = "./JOI_R2"
OUT_DIR = os.path.join(R2_DIR, "Cluster_out_SIGN_CHANNEL")
RESULT_TSV = os.path.join(R2_DIR, "results_sign_channel.tsv")
AGREE_TSV = os.path.join(R2_DIR, "results_sign_channel_agreement.tsv")

FEAT_DIM = 16
PROP_BLOCK = 16   # feature columns propagated together on the GPU
FEAT_SEEDS = [0, 1]
HOPS = [2, 4]
# The Leiden hybrid curves of Figure 4 end at a paper-node granularity of
# 1.6e-3 (Sociology) down to 1.8e-4 (Physics); with k-means G is close to k/N,
# so k <= 2000 covers that range in every field; 4000 adds a margin above
# it. Larger k only adds points
# outside it, at the highest cost.
N_CLUSTERS = [50, 100, 250, 500, 1000, 2000, 4000]
# the second feature seed only serves as a reference for the agreement
CEIL_METHODS = ["SUM", "CONCAT"]
CEIL_CLUSTERS = [250, 1000]


# ---------------------------------------------------------------------------
# labels and granularity, as in the Leiden pipeline
# ---------------------------------------------------------------------------
def load_labels():
    # rerun_leiden_joi imports igraph and leidenalg at module level, which the
    # GPU environment may lack; the label loader itself does not use them, so
    # stand-ins are registered only when the real modules are missing.
    import importlib.util
    import types
    for mod in ("leidenalg", "igraph"):
        if mod not in sys.modules and importlib.util.find_spec(mod) is None:
            sys.modules[mod] = types.ModuleType(mod)
    from rerun_leiden_joi import load_paperfielddict
    return load_paperfielddict()


def granularity(labels):
    _, sizes = np.unique(labels, return_counts=True)
    return float(len(labels) / np.sum(sizes.astype(np.float64) ** 2))


def label_nmi(papers, labels, pfd):
    from clusim.clustering import Clustering
    import clusim.sim as sim
    common = [i for i, p in enumerate(papers) if int(p) in pfd]
    d1 = {j: pfd[int(papers[i])] for j, i in enumerate(common)}
    d2 = {j: [int(labels[i])] for j, i in enumerate(common)}
    return (sim.nmi(Clustering(elm2clu_dict=d1), Clustering(elm2clu_dict=d2)),
            len(common))


# ---------------------------------------------------------------------------
def giant_component_edges(edges):
    """
    Citations whose endpoints lie in the largest weakly connected component
    of the citation network, the paper set clustered in the Leiden runs
    (Table 1, 'Clustered'). Other components share no path with it, so
    dropping them changes no embedding of a paper inside it.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    ids = np.array(sorted({x for e in edges for x in e}), dtype=np.int64)
    e = np.asarray(edges, dtype=np.int64)
    s, d = np.searchsorted(ids, e[:, 0]), np.searchsorted(ids, e[:, 1])
    g = sp.coo_matrix((np.ones(len(e), dtype=np.int8), (s, d)),
                      shape=(len(ids), len(ids)))
    _, lab = connected_components(g, directed=True, connection="weak")
    big = np.bincount(lab).argmax()
    keep = lab[s] == big
    return [tuple(x) for x in e[keep].tolist()]


def paper_features(papers, feat_dim, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((len(papers), feat_dim)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X


def propagate(edges, net_type, r_layers, papers, Xp, hops, device):
    """Embeddings of the paper nodes at the requested hops: {h: (n, d)}."""
    import torch

    src, dst, w, node_set, _ = build_edges(edges, net_type, r_layers)
    pos = {int(n): i for i, n in enumerate(sorted(node_set))}
    n = len(pos)
    n_edges = len(src)
    idx = torch.tensor([[pos[s] for s in src], [pos[d] for d in dst]],
                       dtype=torch.long)
    vals = torch.tensor(w, dtype=torch.float32)
    del src, dst, w, node_set
    gc.collect()
    adj = torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce().to(device)
    del idx, vals

    ppos = torch.tensor([pos[int(p) * 10] for p in papers], dtype=torch.long)
    ppos_d = ppos.to(device)

    # Propagation acts on each feature column separately, so the columns are
    # propagated in blocks of at most PROP_BLOCK; the result is identical and
    # GPU memory does not grow with the feature dimension.
    parts = {h: [] for h in hops}
    for c0 in range(0, Xp.shape[1], PROP_BLOCK):
        X = torch.zeros((n, min(PROP_BLOCK, Xp.shape[1] - c0)),
                        dtype=torch.float32)
        X[ppos] = torch.from_numpy(
            np.ascontiguousarray(Xp[:, c0:c0 + PROP_BLOCK]))
        cur = X.to(device)
        del X
        for h in range(1, max(hops) + 1):
            cur = torch.sparse.mm(adj, cur)
            if h in hops:
                parts[h].append(cur[ppos_d].cpu().numpy())
        del cur
    out = {h: np.concatenate(parts[h], 1) for h in hops}
    del adj
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, n, n_edges


def kmeans(X, k, seed, n_iter=20):
    import faiss
    X = np.ascontiguousarray(X, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    k = min(k, len(X))
    d = X.shape[1]
    km = faiss.Clustering(d, k)
    km.niter, km.seed, km.verbose = n_iter, seed, False
    if faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(d))
    else:
        index = faiss.IndexFlatL2(d)
    km.train(X, index)
    _, labels = index.search(X, 1)
    return labels.ravel()


def save_clu(papers, labels, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for p, c in zip(papers, labels):
            f.write(f"{int(p)}\t{int(c)}\n")


# ---------------------------------------------------------------------------
def run_field(field, edges, pfd, args, device, rows, agree):
    w = {"CC": args.alpha, "BC": args.beta, "DC": args.tau}
    chans = [c for c in ("CC", "BC", "DC") if w[c] > 0]
    r_of = {"CC": [0, 1, 0, 0], "BC": [0, 0, 1, 0], "DC": [0, 0, 0, 1]}
    r_sum = [0, args.alpha, args.beta, args.tau]
    wtag = f"a{args.alpha:.2f}_b{args.beta:.2f}_t{args.tau:.2f}"

    n_all = len({x for e in edges for x in e})
    edges = giant_component_edges(edges)
    papers = np.array(sorted({x for e in edges for x in e}), dtype=np.int64)
    print(f"\n[{field}] giant component {len(papers):,} of {n_all:,} papers "
          f"(Table 1 reports the same set), {len(edges):,} citations, "
          f"weights CC={args.alpha:.2f} BC={args.beta:.2f} DC={args.tau:.2f}",
          flush=True)

    # a representation at hop H uses every even hop up to H, so propagate all
    # of them even when only the largest hop is requested (e.g. --hops 4)
    prop_hops = sorted(set(range(2, max(args.hops) + 1, 2)) | set(args.hops))

    reps = {}
    for fs in args.feat_seeds:
        Xp = paper_features(papers, args.feat_dim, fs)
        emb = {}
        to_prop = [] if args.only_sum else [(c, r_of[c]) for c in chans]
        for name, r in to_prop + [("SUM", r_sum)]:
            t0 = time.time()
            emb[name], n_nodes, n_edges = propagate(
                edges, "DC-T2", r, papers, Xp, prop_hops, device)
            z = int((np.abs(emb[name][min(args.hops)]).sum(axis=1) == 0).sum())
            print(f"  seed={fs} {name:<4} {n_nodes:,} nodes {n_edges:,} "
                  f"directed edges, no signal for {z:,} papers "
                  f"({time.time()-t0:.0f}s)", flush=True)
            rows.append({"field": field, "kind": "zero_rows", "method": name,
                         "feat_seed": fs, "value": z})

        # hop-2 identity
        if 2 in args.hops and not args.only_sum:
            ref = sum(w[c] ** 2 * emb[c][2] for c in chans)
            err = float(np.abs(emb["SUM"][2] - ref).max()
                        / (np.abs(emb["SUM"][2]).max() + 1e-30))
            print(f"  seed={fs} hop-2 identity SUM = sum_c w_c^2 C_c: "
                  f"max rel. error {err:.1e}", flush=True)
            if err > 1e-4:
                sys.exit("hop-2 identity failed; layer weights are not what "
                         "this script assumes")

        raw = None
        if not args.no_raw:
            t0 = time.time()
            raw, _, n_edges = propagate(
                edges, "DC-T1", [1, 0, 0], papers, Xp,
                list(range(1, max(args.hops) + 1)), device)
            print(f"  seed={fs} RAW  {n_edges:,} directed edges "
                  f"({time.time()-t0:.0f}s)", flush=True)

        for H in args.hops:
            even = range(2, H + 1, 2)
            if not args.only_sum:
                for c in chans:
                    reps[(c, fs, H)] = np.concatenate(
                        [emb[c][h] for h in even], 1)
                reps[("CONCAT", fs, H)] = np.concatenate(
                    [np.concatenate([w[c] ** h * emb[c][h] for c in chans], 1)
                     for h in even], 1)
            reps[("SUM", fs, H)] = np.concatenate([emb["SUM"][h] for h in even],
                                                  1)
            if raw is not None:
                reps[("RAW", fs, H)] = np.concatenate(
                    [raw[h] for h in range(1, H + 1)], 1)
            if args.only_sum:
                continue
            lin = sum(w[c] ** H * emb[c][H] for c in chans)
            cross = float(np.linalg.norm(emb["SUM"][H] - lin)
                          / (np.linalg.norm(emb["SUM"][H]) + 1e-30))
            rows.append({"field": field, "kind": "cross_path_norm",
                         "feat_seed": fs, "hop": H, "value": cross})
            print(f"  seed={fs} hop={H}: cross-layer share of SUM "
                  f"{cross:.4f}", flush=True)
        del emb, raw, Xp
        gc.collect()

    # 1. performance
    labels = {}
    s0 = args.feat_seeds[0]
    for (name, fs, H), M in reps.items():
        for k in args.clusters:
            if fs != s0 and (name not in args.ceiling_methods
                             or k not in args.ceiling_clusters):
                continue
            t0 = time.time()
            lab = kmeans(M, k, args.kmeans_seed)
            labels[(name, fs, H, k)] = lab
            g = granularity(lab)
            nmi, n_eval = (label_nmi(papers, lab, pfd)
                           if (pfd is not None and fs == s0) else (np.nan, 0))
            rows.append({"field": field, "kind": "partition", "method": name,
                         "weights": wtag, "feat_seed": fs, "hop": H, "k": k,
                         "n_clusters": int(len(np.unique(lab))),
                         "granularity": g, "nmi": nmi,
                         "n_evaluated": n_eval})
            if not args.no_save_clu:
                fn = (f"SIGNCH_{name}_{field}_{wtag}_hop{H}_k{k}"
                      f"_fd{args.feat_dim}_s{fs}.clu")
                save_clu(papers, lab, os.path.join(args.out_dir, fn))
            print(f"  {name:<6} s={fs} hop={H} k={k:>6} G={g:.3e} "
                  f"NMI={nmi:.4f} ({time.time()-t0:.0f}s)", flush=True)
    del reps
    gc.collect()

    # save the performance table before the agreement step
    pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)

    # 2. agreement between methods
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    names = ["SUM", "CONCAT"] + chans + ([] if args.no_raw else ["RAW"])
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append(((a, s0), (b, s0), f"{a} vs {b}"))
    for s1 in args.feat_seeds[1:]:
        for a in names:
            pairs.append(((a, s0), (a, s1), f"{a} s{s0} vs s{s1}"))
        # different method and different features: the fair counterpart of
        # the seed pairs, since same-seed method pairs share X
        for a, b in (("SUM", "CONCAT"), ("CONCAT", "SUM")):
            pairs.append(((a, s0), (b, s1), f"{a} s{s0} vs {b} s{s1}"))
    rng = np.random.default_rng(0)
    for H in args.hops:
        for k in args.clusters:
            for (n1, f1), (n2, f2), tag in pairs:
                ka, kb = (n1, f1, H, k), (n2, f2, H, k)
                if ka not in labels or kb not in labels:
                    continue
                x, y = labels[ka], labels[kb]
                nmi = normalized_mutual_info_score(x, y)
                nmi0 = normalized_mutual_info_score(x, rng.permutation(y))
                ari = adjusted_rand_score(x, y)
                agree.append({"field": field, "weights": wtag, "hop": H,
                              "k": k, "pair": tag, "nmi": nmi,
                              "nmi_chance": nmi0,
                              "nmi_above_chance": (nmi - nmi0) / (1 - nmi0),
                              "ari": ari})
                print(f"  hop={H} k={k:>6} {tag:<20} NMI={nmi:.4f} "
                      f"(chance {nmi0:.4f}) ARI={ari:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=["Sociology"])
    ap.add_argument("--alpha", type=float, default=1 / 3, help="CC (citing)")
    ap.add_argument("--beta", type=float, default=1 / 3, help="BC (cited)")
    ap.add_argument("--tau", type=float, default=1 / 3, help="DC (pseudo)")
    ap.add_argument("--feat-seeds", nargs="*", type=int, default=FEAT_SEEDS)
    ap.add_argument("--kmeans-seed", type=int, default=42)
    ap.add_argument("--hops", nargs="*", type=int, default=HOPS)
    ap.add_argument("--clusters", nargs="*", type=int, default=N_CLUSTERS)
    ap.add_argument("--ceiling-methods", nargs="*", default=CEIL_METHODS,
                    help="methods clustered again under the other seeds")
    ap.add_argument("--ceiling-clusters", nargs="*", type=int,
                    default=CEIL_CLUSTERS,
                    help="k values clustered again under the other seeds")
    ap.add_argument("--feat-dim", type=int, default=FEAT_DIM)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default=RESULT_TSV)
    ap.add_argument("--agreement", default=AGREE_TSV)
    ap.add_argument("--no-save-clu", action="store_true")
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--only-sum", action="store_true",
                    help="propagate and cluster the hybrid reading (SUM) only")
    ap.add_argument("--no-labels", action="store_true",
                    help="skip label NMI (agreement only)")
    args = ap.parse_args()
    if any(h % 2 for h in args.hops):
        sys.exit("hops must be even")
    # fail now rather than after hours of clustering
    import faiss  # noqa: F401
    import sklearn.metrics  # noqa: F401
    if not args.no_labels:
        import clusim.sim  # noqa: F401

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    pfd = None
    if not args.no_labels:
        print("loading L2 labels ...", flush=True)
        pfd = load_labels()

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    bad = [f for f in args.fields if f not in name2id]
    if bad:
        sys.exit(f"unknown field(s): {bad}")
    target = [name2id[f] for f in args.fields]
    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)

    rows, agree = [], []
    for fos in target:
        run_field(fos_names[fos], field_edges[fos], pfd, args, device,
                  rows, agree)
        pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
        pd.DataFrame(agree).to_csv(args.agreement, sep="\t", index=False)
        field_edges[fos] = None
        gc.collect()
    print(f"\nwrote {args.result} and {args.agreement}")


if __name__ == "__main__":
    main()
