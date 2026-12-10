#!/usr/bin/env python3
"""
Where do pseudo-nodes end up?

For DC Type 2 the clustering is run on papers *and* pseudo-nodes, but only
papers are evaluated. Each pseudo-node P sits on a citation i -> j and has
exactly two neighbours: the clustering nodes of i and j. So for every P there
are three possible outcomes:

    agree_i   : P joins i's community, and i and j are in different communities
    agree_j   : P joins j's community, and i and j are in different communities
    together  : i and j are in the same community (P may or may not join them)
    isolated  : P is in a community containing neither i nor j

The toy calculation in section6_rederivation.md showed the merge threshold for
a dangling node changes by two orders of magnitude depending on whether the
boundary pseudo-node is assigned to the hub side or the dangling side. This
script measures which way it actually goes, and whether the answer depends on
the degree of the two endpoints.

Usage
-----
    python pseudo_assignment.py --field Sociology --gammas 1.0 5.0 10.0

Outputs
-------
    pseudo_assignment.csv   one row per (field, gamma, degree bucket)
    pseudo_examples.csv     per-citation detail for a subsample
"""

import argparse
import csv
import gc
import sys
import time
from collections import Counter, defaultdict

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from gcc_test import (  # noqa: E402
    DEFAULT_FOS,
    PHYSICS_FOS,
    load_field_edges,
    load_fos_names,
    normNodesplitNetwork_BC_CC_DCT2,
)


def build_t2(edges):
    """DC-only Type 2 graph, plus a map pseudo-node name -> (citing, cited)."""
    wel = normNodesplitNetwork_BC_CC_DCT2(edges, [0, 0, 0, 1])
    wel = [e for e in wel if e[2] != 0]

    # reproduce the pseudo-node indexing used by the builder
    pseudo_of = {}
    for idx, (i, j) in enumerate(edges):
        pseudo_of[idx * 10 + 3] = (i, j)

    G = ig.Graph.TupleList(wel, directed=False, weights=True)
    G = G.connected_components(mode="weak").giant()
    return G, pseudo_of


def analyse(G, pseudo_of, gamma, degree, field):
    part = leidenalg.find_partition(
        G,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=gamma,
        weights="weight",
    )
    memb = np.asarray(part.membership)
    names = np.asarray(G.vs["name"])
    name2idx = {int(n): k for k, n in enumerate(names)}

    # community of each paper
    rows = []
    counts = Counter()
    bucket_counts = defaultdict(Counter)

    for pname, (i, j) in pseudo_of.items():
        pi = name2idx.get(pname)
        if pi is None:
            continue
        ci_idx = name2idx.get(i * 10)
        cj_idx = name2idx.get(j * 10)
        if ci_idx is None or cj_idx is None:
            continue

        cP, ci, cj = memb[pi], memb[ci_idx], memb[cj_idx]

        if ci == cj:
            outcome = "together" if cP == ci else "together_P_out"
        elif cP == ci:
            outcome = "with_citing"
        elif cP == cj:
            outcome = "with_cited"
        else:
            outcome = "isolated"

        counts[outcome] += 1

        # degree bucket: which endpoint has more citations
        di, dj = degree.get(i, 0), degree.get(j, 0)
        if di == 0 or dj == 0:
            bucket = "na"
        else:
            ratio = dj / di  # cited degree over citing degree
            if ratio >= 10:
                bucket = "cited_hub"      # cited paper much better connected
            elif ratio <= 0.1:
                bucket = "citing_hub"
            else:
                bucket = "comparable"
        bucket_counts[bucket][outcome] += 1

        if len(rows) < 5000:
            rows.append(
                {
                    "field": field, "gamma": gamma,
                    "citing": i, "cited": j,
                    "deg_citing": di, "deg_cited": dj,
                    "outcome": outcome,
                }
            )

    n_comm = len(set(memb.tolist()))
    summary = []
    total = sum(counts.values())
    for bucket, c in bucket_counts.items():
        tot_b = sum(c.values())
        row = {"field": field, "gamma": gamma, "bucket": bucket,
               "n_pseudo": tot_b, "n_communities": n_comm}
        for k in ("together", "together_P_out", "with_citing",
                  "with_cited", "isolated"):
            row[k] = c.get(k, 0)
            row[f"{k}_frac"] = c.get(k, 0) / tot_b if tot_b else np.nan
        summary.append(row)

    overall = {"field": field, "gamma": gamma, "bucket": "ALL",
               "n_pseudo": total, "n_communities": n_comm}
    for k in ("together", "together_P_out", "with_citing",
              "with_cited", "isolated"):
        overall[k] = counts.get(k, 0)
        overall[f"{k}_frac"] = counts.get(k, 0) / total if total else np.nan
    summary.append(overall)

    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None,
                    help="field names; default is all six")
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--gammas", nargs="*", type=float,
                    default=[1.0, 5.0, 10.0, 20.0])
    ap.add_argument("--out", default="./pseudo_assignment.csv")
    ap.add_argument("--examples", default="./pseudo_examples.csv")
    args = ap.parse_args()

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}

    if args.fields:
        missing = [f for f in args.fields if f not in name2id]
        if missing:
            sys.exit(f"unknown field(s): {missing}")
        target = [name2id[f] for f in args.fields]
    else:
        target = list(DEFAULT_FOS)
    if args.no_physics:
        target = [f for f in target if f != PHYSICS_FOS]

    print("fields: " + ", ".join(fos_names[f] for f in target), flush=True)

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    for f in target:
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,} citations",
              flush=True)

    all_summary, all_rows = [], []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]

        degree = Counter()
        for i, j in edges:
            degree[i] += 1
            degree[j] += 1

        print(f"\n=== {field} ===", flush=True)
        t0 = time.time()
        G, pseudo_of = build_t2(edges)
        print(f"  graph: {G.vcount():,} nodes, {G.ecount():,} edges "
              f"({time.time()-t0:.0f}s)", flush=True)

        for gamma in args.gammas:
            t0 = time.time()
            summary, rows = analyse(G, pseudo_of, gamma, degree, field)
            all_summary += summary
            all_rows += rows
            o = [s for s in summary if s["bucket"] == "ALL"][0]
            print(f"  gamma={gamma:>5}: communities={o['n_communities']:>9,}  "
                  f"together={o['together_frac']:.3f}  "
                  f"with_citing={o['with_citing_frac']:.3f}  "
                  f"with_cited={o['with_cited_frac']:.3f}  "
                  f"isolated={o['isolated_frac']:.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            # checkpoint after every run
            pd.DataFrame(all_summary).to_csv(args.out, index=False)
            gc.collect()

        del G, pseudo_of, degree
        field_edges[fos] = None
        gc.collect()

    pd.DataFrame(all_summary).to_csv(args.out, index=False)
    pd.DataFrame(all_rows).to_csv(args.examples, index=False)
    print(f"\nwrote {args.out} and {args.examples}")


if __name__ == "__main__":
    main()
