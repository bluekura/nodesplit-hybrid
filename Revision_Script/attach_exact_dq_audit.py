#!/usr/bin/env python3
"""
Exact dQ audit: does sign(w1 - w2) alone predict pseudo-node attachment?

Reproduces, with CSV output, the toy-network check behind the numbers cited in
Section 6 and the Figure 8 caption ("gain-only prediction accuracy 1.0000
first pass, 0.9994 converged; |penalty|/|gain| <= 0.01 for gamma = 1-20").
Originally run inline (not saved to a file) on 2026-09-07.

For each pseudo-node p on citation i -> j, once i and j land in different
communities:

    dQ(A) - dQ(B) = (w1 - w2)                                    <- gain
                    - (gamma/W') (w1 + w2) (S_A - S_B)            <- penalty

with w1 = 1/n_i, w2 = 1/n_j, and S_A, S_B the community strengths (p's own
strength excluded from both). "gain_only" tests whether sign(w1-w2) alone
predicts which side p actually joined; "vol_only" tests the volume-only
prediction (join the smaller community) it replaces.

Two partition states are audited per gamma: after the first local-moving
pass (Optimiser.move_nodes from all-singletons) and after Leiden converges
(find_partition, default n_iterations=2).

Usage
-----
    python attach_exact_dq_audit.py
    python attach_exact_dq_audit.py --n-nodes 3000 --seed 2 \\
        --gammas 1 5 10 20 --out ./attach_exact_dq_audit.csv
"""

import argparse
import random
import sys

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from gcc_test import normNodesplitNetwork_BC_CC_DCT2  # noqa: E402


def make_toy(n_nodes, seed):
    """
    Original generator: directed preferential attachment (in-degree only,
    Price's-model style) with a 15% uniform-random admixture, 1-4 references
    per paper. Not pure BA: variable out-degree, directed, and mixed with
    random links so the graph is not a pure tree.
    """
    rng = random.Random(seed)
    edges, targets = [], []
    for i in range(1, n_nodes):
        for _ in range(rng.randint(1, 4)):
            if targets and rng.random() < 0.85:
                j = rng.choice(targets)
            else:
                j = rng.randint(0, n_nodes - 1)
            if j != i:
                edges.append((i, j))
                targets.append(j)
    return list(set(edges))


def make_ba(n_nodes, seed, m=3):
    """
    Pure Barabasi-Albert: undirected, fixed degree m per new node, no random
    admixture. Built with networkx (igraph's Barabasi generator does not take
    a seed) and returned as a directed edge list, each new node's m links
    pointing from it to the earlier node it attached to (the citation
    convention: newer paper cites older), so the rest of the pipeline
    (normNodesplitNetwork_BC_CC_DCT2 etc.) does not need to change.
    """
    import networkx as nx
    G = nx.barabasi_albert_graph(n_nodes, m, seed=seed)
    edges = []
    for u, v in G.edges():
        # BA grows node-by-node; the higher-indexed endpoint is the newer
        # paper, so it is the citing side
        citer, cited = (u, v) if u > v else (v, u)
        edges.append((citer, cited))
    return edges


def build_t2(edges):
    wel = [e for e in normNodesplitNetwork_BC_CC_DCT2(edges, [0, 0, 0, 1])
           if e[2] != 0]
    w_of = {}
    for s, d, w in wel:
        if d % 10 == 3:
            w_of.setdefault(d, {})[s] = w
    pseudo_of = {idx * 10 + 3: (i, j) for idx, (i, j) in enumerate(edges)}
    G = ig.Graph.TupleList(wel, directed=False, weights=True)
    G = G.connected_components("weak").giant()
    return G, w_of, pseudo_of


def audit(G, w_of, pseudo_of, memb, label, gamma, strength, n2i, objective='rb'):
    nc = memb.max() + 1
    S = np.zeros(nc)                       # RB: community strength (weighted)
    np.add.at(S, memb, strength)
    Wp = strength.sum()

    n_count = np.zeros(nc)                 # CPM: community node count (size 1 each)
    np.add.at(n_count, memb, 1.0)

    acc_exact, acc_gain, acc_vol = [], [], []
    gain_mag, pen_mag = [], []
    for pn, (i, j) in pseudo_of.items():
        pi, ii, jj = n2i.get(pn), n2i.get(i * 10), n2i.get(j * 10)
        if pi is None or ii is None or jj is None:
            continue
        cI, cJ, cP = memb[ii], memb[jj], memb[pi]
        if cI == cJ or (cP != cI and cP != cJ):
            continue
        w = w_of.get(pn, {})
        w1, w2 = w.get(i * 10), w.get(j * 10)
        if w1 is None or w2 is None:
            continue
        gain = w1 - w2
        chose_I = (cP == cI)
        if objective == "rb":
            SA = S[cI] - (strength[pi] if cP == cI else 0)
            SB = S[cJ] - (strength[pi] if cP == cJ else 0)
            pen = -(gamma / Wp) * ((w1 + w2) * (SA - SB))
            SA_v, SB_v = SA, SB
        else:  # cpm: node sizes only, no weighted volume term
            nA = n_count[cI] - (1.0 if cP == cI else 0)
            nB = n_count[cJ] - (1.0 if cP == cJ else 0)
            pen = -gamma * (nA - nB)
            SA_v, SB_v = nA, nB
        exact = gain + pen
        if exact != 0:
            acc_exact.append((exact > 0) == chose_I)
        if gain != 0:
            acc_gain.append((gain > 0) == chose_I)
        if SA_v != SB_v:
            acc_vol.append((SA_v < SB_v) == chose_I)
        gain_mag.append(abs(gain))
        pen_mag.append(abs(pen))

    gm, pm = np.mean(gain_mag), np.mean(pen_mag)
    row = {
        "objective": objective, "gamma": gamma, "stage": label,
        "n_choices": len(acc_exact),
        "n_communities": int(nc),
        "acc_exact": float(np.mean(acc_exact)) if acc_exact else np.nan,
        "acc_gain_only": float(np.mean(acc_gain)) if acc_gain else np.nan,
        "acc_vol_only": float(np.mean(acc_vol)) if acc_vol else np.nan,
        "mean_abs_gain": float(gm), "mean_abs_penalty": float(pm),
        "penalty_gain_ratio": float(pm / gm) if gm else np.nan,
    }
    print(f"  g={gamma:>5} {label:<20} n={row['n_choices']:>6,} "
          f"exact={row['acc_exact']:.4f} gain_only={row['acc_gain_only']:.4f} "
          f"vol_only={row['acc_vol_only']:.4f} | |gain|={gm:.5f} "
          f"|pen|={pm:.5f} ratio={row['penalty_gain_ratio']:.4f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-nodes", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--gammas", nargs="*", type=float, default=None,
                    help="default: 1/5/10/20 for --objective rb (matches the "
                         "manuscript's RB sweep), 0.001/0.005/0.01/0.02/0.05 "
                         "for --objective cpm (CPM's penalty is a node-count "
                         "term, gamma*(n_A-n_B), so it lives on a different "
                         "scale; these values span accuracy above 99% down "
                         "to visible breakdown)")
    ap.add_argument("--graph", choices=["mixed", "ba"], default="mixed",
                    help="mixed: original preferential-attachment + 15%% "
                         "random generator. ba: pure Barabasi-Albert "
                         "(igraph.Graph.Barabasi, fixed out-degree m).")
    ap.add_argument("--ba-m", type=int, default=3,
                    help="edges per new node for --graph ba")
    ap.add_argument("--objective", choices=["rb", "cpm"], default="rb",
                    help="rb: configuration-model penalty (gamma/W')*(w1+w2)*"
                         "(S_A-S_B), community 'size' = weighted strength. "
                         "cpm: constant-Potts penalty gamma*(n_A-n_B), "
                         "community 'size' = node count (pseudo-nodes count "
                         "as size 1, same as papers) -- this is the setting "
                         "predicted to break gain-only attachment, since the "
                         "penalty no longer scales with the pseudo-node's "
                         "own tiny weight.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.gammas is None:
        args.gammas = ([1.0, 5.0, 10.0, 20.0] if args.objective == "rb"
                       else [0.001, 0.005, 0.01, 0.02, 0.05])

    if args.out is None:
        base = "attach_exact_dq_audit" if args.graph == "mixed" \
            else "attach_exact_dq_audit_ba"
        args.out = f"./{base}_{args.objective}.csv"

    edges = (make_toy(args.n_nodes, args.seed) if args.graph == "mixed"
             else make_ba(args.n_nodes, args.seed, args.ba_m))
    G, w_of, pseudo_of = build_t2(edges)
    names = np.asarray(G.vs["name"], dtype=np.int64)
    strength = np.asarray(G.strength(weights="weight"))
    n2i = {int(n): k for k, n in enumerate(names)}
    print(f"toy graph ({args.graph}): {G.vcount():,} nodes, "
          f"{G.ecount():,} edges, {len(edges):,} citations", flush=True)

    ptype = (leidenalg.RBConfigurationVertexPartition if args.objective == "rb"
             else leidenalg.CPMVertexPartition)
    # CPM's node_sizes must be passed explicitly; the default (all 1) is
    # exactly the setting under test, so pass it anyway for clarity
    node_sizes = [1] * G.vcount()

    def make_partition(**kwargs):
        if args.objective == "cpm":
            return ptype(G, resolution_parameter=kwargs.get("resolution_parameter", 1.0),
                        weights="weight", node_sizes=node_sizes,
                        initial_membership=kwargs.get("initial_membership"))
        return ptype(G, resolution_parameter=kwargs.get("resolution_parameter", 1.0),
                    weights="weight",
                    initial_membership=kwargs.get("initial_membership"))

    rows = []
    for g in args.gammas:
        P = make_partition(resolution_parameter=g,
                           initial_membership=list(range(G.vcount())))
        opt = leidenalg.Optimiser()
        opt.set_rng_seed(0)
        opt.move_nodes(P)
        rows.append(audit(G, w_of, pseudo_of, np.asarray(P.membership),
                          "first local move", g, strength, n2i, args.objective))

        if args.objective == "cpm":
            P2 = leidenalg.find_partition(
                G, leidenalg.CPMVertexPartition, resolution_parameter=g,
                weights="weight", node_sizes=node_sizes,
                n_iterations=2, seed=0)
        else:
            P2 = leidenalg.find_partition(
                G, leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=g, weights="weight",
                n_iterations=2, seed=0)
        rows.append(audit(G, w_of, pseudo_of, np.asarray(P2.membership),
                          "converged", g, strength, n2i, args.objective))
        print(flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
