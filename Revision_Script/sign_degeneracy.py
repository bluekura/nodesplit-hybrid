#!/usr/bin/env python3
"""
Is the DC-T1 SIGN embedding degenerate?

In DC-only mode the only connected nodes are clustering nodes, so the one-hot
type feature X is the same vector e_0 for every one of them. If the propagation
matrix is row-stochastic, then A^k X = X for all k and every paper ends up with
an identical embedding, leaving k-means nothing to separate but floating-point
noise.

This script checks, per field and per method:

  1. row sums of the propagation matrix restricted to clustering nodes
  2. the per-dimension spread of the clustering-node embeddings at each hop
  3. the rank of the centred embedding matrix
  4. how much of that spread survives the L2 normalisation done before k-means

If DC-T1 comes out with near-zero spread and rank 0 while DC-T2 does not, the
Figure 11 comparison is not measuring the pseudo-node mechanism.

Usage
-----
    python sign_degeneracy.py --fields Sociology --hops 2 4
    python sign_degeneracy.py                      # all six fields, hops 2 4 6 8

Requires the same environment as 07_R_SIGN_TEST.ipynb (torch, torch_geometric).
Falls back to a dense numpy path with --no-torch for small fields.
"""

import argparse
import csv
import gc
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from gcc_test import (  # noqa: E402
    DEFAULT_FOS,
    PHYSICS_FOS,
    load_field_edges,
    load_fos_names,
)


# ---------------------------------------------------------------------------
# builders, copied from 07_R_SIGN_TEST.ipynb cell 2 (edge lists only)
# ---------------------------------------------------------------------------
def build_edges_DCT1(raw_edgelist, r_layers=(1, 0, 0)):
    sumw = defaultdict(lambda: [0] * 3)
    raw, node_set = [], set()
    for a, b in raw_edgelist:
        cn_citing, cn_cited = a * 10, b * 10
        raw.append((cn_cited, a * 10 + 1, 1))
        sumw[cn_cited][1] += 1
        raw.append((cn_citing, b * 10 + 2, 2))
        sumw[cn_citing][2] += 1
        raw.append((cn_citing, cn_cited, 0))
        sumw[cn_cited][0] += 1
        sumw[cn_citing][0] += 1
        node_set.update([cn_citing, cn_cited, a * 10 + 1, b * 10 + 2])

    S, D, W = [], [], []
    for s, d, l in raw:
        if sumw[s][l] == 0 or r_layers[l] == 0:
            continue
        w_fwd = r_layers[l] / sumw[s][l]
        S.append(s); D.append(d); W.append(w_fwd)
        if l == 0:
            s_rev = sumw[d][l]
            w_rev = r_layers[l] / s_rev if s_rev > 0 else w_fwd
        else:
            w_rev = w_fwd
        S.append(d); D.append(s); W.append(w_rev)
    return S, D, W, node_set, 3


def build_edges_DCT2(raw_edgelist, r_layers=(0, 0, 0, 1)):
    sumw = defaultdict(lambda: [0] * 4)
    raw, node_set = [], set()
    k = 0
    for a, b in raw_edgelist:
        cn_citing, cn_cited = a * 10, b * 10
        pseudo = k * 10 + 3
        k += 1
        raw.append((cn_cited, a * 10 + 1, 1))
        sumw[cn_cited][1] += 1
        raw.append((cn_citing, b * 10 + 2, 2))
        sumw[cn_citing][2] += 1
        raw.append((cn_citing, pseudo, 3))
        raw.append((cn_cited, pseudo, 3))
        sumw[cn_citing][3] += 1
        sumw[cn_cited][3] += 1
        node_set.update([cn_citing, cn_cited, a * 10 + 1, b * 10 + 2, pseudo])

    S, D, W = [], [], []
    for s, d, l in raw:
        if sumw[s][l] == 0 or r_layers[l] == 0:
            continue
        w = r_layers[l] / sumw[s][l]
        S += [s, d]; D += [d, s]; W += [w, w]
        node_set.add(d)
    return S, D, W, node_set, 4


BUILDERS = {"DC-T1": (build_edges_DCT1, (1, 0, 0)),
            "DC-T2": (build_edges_DCT2, (0, 0, 0, 1))}


# ---------------------------------------------------------------------------
def diagnose(label, edges, hops, field):
    import scipy.sparse as sp

    builder, r_layers = BUILDERS[label]
    S, D, W, node_set, n_types = builder(edges, r_layers)

    nodes = sorted(node_set)
    idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)

    rows = np.fromiter((idx[s] for s in S), dtype=np.int64, count=len(S))
    cols = np.fromiter((idx[d] for d in D), dtype=np.int64, count=len(D))
    A = sp.csr_matrix((np.asarray(W, dtype=np.float64), (rows, cols)),
                      shape=(N, N))
    del rows, cols, S, D, W
    gc.collect()

    names = np.asarray(nodes, dtype=np.int64)
    types = names % 10
    clu = np.where(types == 0)[0]

    # X: one-hot of node type, exactly as _build_pyg_data does
    X = np.zeros((N, n_types), dtype=np.float64)
    for t in range(n_types):
        X[types == t, t] = 1.0

    rowsum = np.asarray(A.sum(axis=1)).ravel()
    rs_clu = rowsum[clu]

    out = []
    cur = X
    xs = [X[clu].copy()]
    for k in range(1, max(hops) + 1):
        cur = A @ cur
        if k in hops or k <= max(hops):
            pass
        xs.append(cur[clu].copy())

    for n_hops in hops:
        emb = np.concatenate(xs[: n_hops + 1], axis=1)
        std = emb.std(axis=0)
        centred = emb - emb.mean(axis=0)
        # rank at a tolerance well below any real signal
        rank = np.linalg.matrix_rank(centred, tol=1e-12) if emb.shape[1] < 64 \
            else np.nan

        # what k-means actually sees: L2-normalised rows
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        embn = emb / norms
        stdn = embn.std(axis=0)

        out.append({
            "field": field, "method": label, "n_hops": n_hops,
            "n_clustering": len(clu),
            "emb_dim": emb.shape[1],
            "rowsum_clu_min": rs_clu.min(), "rowsum_clu_max": rs_clu.max(),
            "rowsum_clu_dev": np.abs(rs_clu - 1).max(),
            "emb_std_max": std.max(), "emb_std_mean": std.mean(),
            "emb_range_max": (emb.max(axis=0) - emb.min(axis=0)).max(),
            "centred_rank": rank,
            "norm_std_max": stdn.max(),
            "n_nonzero_dims": int((np.abs(emb).max(axis=0) > 1e-12).sum()),
            "degenerate": bool(std.max() < 1e-10),
        })

    del A, X, xs, cur
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--hops", nargs="*", type=int, default=[2, 4, 6, 8])
    ap.add_argument("--out", default="./sign_degeneracy.csv")
    args = ap.parse_args()

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    if args.fields:
        bad = [f for f in args.fields if f not in name2id]
        if bad:
            sys.exit(f"unknown field(s): {bad}")
        target = [name2id[f] for f in args.fields]
    else:
        target = list(DEFAULT_FOS)
    if args.no_physics:
        target = [f for f in target if f != PHYSICS_FOS]

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)

    rows = []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]
        print(f"\n=== {field}: {len(edges):,} citations ===", flush=True)
        for label in ("DC-T1", "DC-T2"):
            res = diagnose(label, edges, args.hops, field)
            rows += res
            for r in res:
                flag = "  <-- DEGENERATE" if r["degenerate"] else ""
                print(f"  {label} hop={r['n_hops']:>2}: "
                      f"dim={r['emb_dim']:>2} nonzero={r['n_nonzero_dims']:>2} "
                      f"rowsum_dev={r['rowsum_clu_dev']:.2e} "
                      f"std_max={r['emb_std_max']:.3e} "
                      f"rank={r['centred_rank']} "
                      f"norm_std_max={r['norm_std_max']:.3e}{flag}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
        field_edges[fos] = None
        gc.collect()

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
