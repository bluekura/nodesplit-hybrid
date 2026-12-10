#!/usr/bin/env python3
"""
Cost measurement for the JOI revision (reviewer 2, point 9).

Point 9 asks for transformed node and edge counts, peak memory, preprocessing
time and clustering time, per method and field. The production runs cannot
supply the last two cleanly: rerun_leiden_joi.py reports one figure for 100
resolutions that also includes the NMI evaluation and the .clu writes, and NMI
is the slower part on DC-T2 because its partitions hold far more communities.
Attributing that to the method would overstate its cost.

So this measures the pipeline stages separately, on a few representative
resolutions rather than the full sweep:

    build      edge-list construction and the igraph object (preprocessing)
    giant      weakly-connected component extraction
    leiden     find_partition alone, nothing else
    rss        resident set size before and after each stage

Resolutions default to the ends and the middle of the production sweep
(0.2-20.0), since Leiden's cost varies strongly with how many communities the
resolution produces.

Usage
-----
    python measure_cost.py --fields Sociology "Computer science"
    python measure_cost.py --gammas 0.2 4.0 20.0 --nproc 1
"""

import argparse
import gc
import os
import resource
import sys
import time
from collections import Counter

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from rerun_leiden_joi import (  # noqa: E402
    BUILDERS as DC_BUILDERS, DEFAULT_FOS, PHYSICS_FOS,
    load_field_edges, load_fos_names,
)

# label, builder, r_layers, directed
# r_layers order follows the notebooks: BC_CC -> [unused, CC, BC];
# DCT1 -> [DC, CC, BC]; DCT2 -> [unused, CC, BC, DC]
CONFIG_SETS = {
    "dc": [
        ("DC-T1", "DCT1", [1, 0, 0], True),
        ("DC-T1-undir", "DCT1", [1, 0, 0], False),
        ("DC-T2", "DCT2", [0, 0, 0, 1], False),
    ],
    "baseline": [
        ("NS-CC", "BC_CC", [0, 1, 0], False),
        ("NS-BC", "BC_CC", [0, 0, 1], False),
    ],
    "hybrid": [
        ("BC-CC-Bal", "BC_CC", [0, 1 / 2, 1 / 2], False),
        ("BC-CC-BCdom", "BC_CC", [0, 1 / 10, 9 / 10], False),
        ("BC-CC-CCdom", "BC_CC", [0, 9 / 10, 1 / 10], False),
        ("BC-CC-DC-T1-Bal", "DCT1", [1 / 3, 1 / 3, 1 / 3], True),
        ("BC-CC-DC-T1-BCCC", "DCT1", [1 / 10, 9 / 20, 9 / 20], True),
        ("BC-CC-DC-T2-Bal", "DCT2", [0, 1 / 3, 1 / 3, 1 / 3], False),
    ],
}
CONFIGS = CONFIG_SETS["dc"]


def build_edgelist(bkey, edges, r_layers, drop_zero):
    """
    BC_CC comes from the original notebook builder, which already skips
    zero-weight edges. DCT1/DCT2 come from rerun_leiden_joi.py and take the
    drop_zero switch. The hybrid layer ratios are all non-zero, so no
    zero-weight edges arise there whichever way the switch is set.
    """
    if bkey == "BC_CC":
        from gcc_test import normNodesplitNetwork_BC_CC
        return normNodesplitNetwork_BC_CC(edges, r_layers)
    return DC_BUILDERS[bkey](edges, r_layers, drop_zero=drop_zero)


GAMMAS = [0.2, 4.0, 20.0]


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def rss_now_gb():
    """Current, not peak: /proc is the only portable source for that."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=["dc"],
                    choices=sorted(CONFIG_SETS),
                    help="dc (default, already measured), hybrid, baseline")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--gammas", nargs="*", type=float, default=GAMMAS)
    ap.add_argument("--zero-drop", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    configs = [c for name in args.set for c in CONFIG_SETS[name]]
    if args.configs:
        want = set(args.configs)
        configs = [c for c in configs if c[0] in want]
    if args.out is None:
        tag = "" if args.set == ["dc"] else "_" + "_".join(args.set)
        args.out = f"./results_JOI_R1_cost{tag}.tsv"
    print(f"configs: {[c[0] for c in configs]}", flush=True)
    print(f"output : {args.out}", flush=True)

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
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,} citations",
              flush=True)

    rows = []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]
        n_cit = len(edges)
        papers = len({p for e in edges for p in e})

        for label, bkey, r_layers, directed in configs:
            gc.collect()
            rss0 = rss_now_gb()

            t0 = time.time()
            wel = build_edgelist(bkey, edges, r_layers, bool(args.zero_drop))
            t_edgelist = time.time() - t0
            n_wel = len(wel)

            t0 = time.time()
            G = ig.Graph.TupleList(wel, directed=directed, weights=True)
            t_graph = time.time() - t0
            n_nodes_full, n_edges_full = G.vcount(), G.ecount()
            del wel
            gc.collect()

            t0 = time.time()
            G = G.connected_components(mode="weak").giant()
            t_giant = time.time() - t0

            n_papers_gcc = sum(1 for v in G.vs if v["name"] % 10 == 0)
            rss_graph = rss_now_gb()

            print(f"\n[{field}] {label} directed={directed}", flush=True)
            print(f"  citations {n_cit:,} -> edge list {n_wel:,} "
                  f"({t_edgelist:.0f}s) -> graph {n_nodes_full:,} nodes "
                  f"{n_edges_full:,} edges ({t_graph:.0f}s)", flush=True)
            print(f"  giant {G.vcount():,} nodes / {n_papers_gcc:,} papers "
                  f"({t_giant:.0f}s), rss {rss_graph:.1f} GB", flush=True)

            for gamma in args.gammas:
                gc.collect()
                t0 = time.time()
                part = leidenalg.find_partition(
                    G, leidenalg.RBConfigurationVertexPartition,
                    resolution_parameter=gamma, weights="weight")
                t_leiden = time.time() - t0

                paper_sizes = Counter()
                for idx, cluster in enumerate(part):
                    for node in cluster:
                        if part.graph.vs[node]["name"] % 10 == 0:
                            paper_sizes[idx] += 1
                s = np.fromiter(paper_sizes.values(), dtype=np.int64,
                                count=len(paper_sizes))
                gran = float(s.sum() / (s.astype(float) ** 2).sum())

                rows.append({
                    "field_name": field, "net_type": label,
                    "directed": directed, "zero_drop": args.zero_drop,
                    "n_citations": n_cit, "n_papers_field": papers,
                    "n_edgelist": n_wel,
                    "n_nodes_full": n_nodes_full, "n_edges_full": n_edges_full,
                    "n_nodes_gcc": G.vcount(), "n_edges_gcc": G.ecount(),
                    "n_papers_gcc": n_papers_gcc,
                    "resolution": gamma, "granularity": gran,
                    "n_paper_clusters": len(paper_sizes),
                    "n_all_clusters": len(part),
                    "t_edgelist_s": t_edgelist, "t_graph_s": t_graph,
                    "t_giant_s": t_giant,
                    "t_preprocess_s": t_edgelist + t_graph + t_giant,
                    "t_leiden_s": t_leiden,
                    "rss_before_gb": rss0, "rss_graph_gb": rss_graph,
                    "rss_peak_gb": rss_gb(),
                })
                print(f"  gamma={gamma:>5}: leiden {t_leiden:>7.0f}s  "
                      f"paper clusters {len(paper_sizes):>8,}  "
                      f"G={gran:.3e}  peak rss {rss_gb():.1f} GB", flush=True)
                del part, paper_sizes
                gc.collect()

            pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
            del G
            gc.collect()

        field_edges[fos] = None
        del edges
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(args.out, sep="\t", index=False)

    print("\n=== preprocessing (single-threaded) ===", flush=True)
    pre = df.drop_duplicates(["field_name", "net_type"])
    print(f"{'field':>18} {'method':>12} {'nodes':>12} {'edges':>13} "
          f"{'prep_s':>8} {'rss_GB':>7}")
    for _, r in pre.iterrows():
        print(f"{r.field_name:>18} {r.net_type:>12} {r.n_nodes_gcc:>12,} "
              f"{r.n_edges_gcc:>13,} {r.t_preprocess_s:>8.0f} "
              f"{r.rss_graph_gb:>7.1f}")

    print("\n=== clustering, per resolution (single-threaded) ===", flush=True)
    print(f"{'field':>18} {'method':>12} {'gamma':>6} {'leiden_s':>9} "
          f"{'clusters':>10}")
    for _, r in df.iterrows():
        print(f"{r.field_name:>18} {r.net_type:>12} {r.resolution:>6.1f} "
              f"{r.t_leiden_s:>9.0f} {r.n_paper_clusters:>10,}")

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
