#!/usr/bin/env python3
"""
JOI round 2: hybrid BC-CC-DC under matched direction, and peak memory.

Reviewer 3 notes that Type 1 and Type 2 are compared under matched direction
only in the DC-only experiment. In the hybrid the manuscript compares BC-CC-DC
Type 1 run as a directed graph with Type 2 run as an undirected one (Table A.1).
This script adds the undirected Type 1, built so that its weights match those
of Type 2 exactly:

  * a citing or cited layer edge enters once, with the weight the paper gave it
    (the directed Type 1 builder writes it in both directions; kept as is in an
    undirected graph that would double the layer weights against Type 2);
  * a direct citation enters with both of its directional weights, which an
    undirected multigraph sums to tau/n_i + tau/n_j, the strength of the
    corresponding pseudo-node in Type 2.

Memory
------
rerun_leiden_joi.py passes the graph and the label dictionary to the pool
inside functools.partial, so every task pickles them and every worker holds its
own copy. Here both live in module globals set before the pool is created; the
workers inherit them by fork and share the pages until written.

--peak-only builds each construction and runs a single resolution in a forked
child, and reports that child's peak resident set size (ru_maxrss via wait4),
after building and at the end of Leiden: the column Reviewer 3 asks to add to
Table C.4.

Usage
-----
    # peak memory, one resolution per construction
    python -u rerun_leiden_hybrid_r2.py --peak-only --gamma 4.0 \\
        2>&1 | tee JOI_R2/peak_memory.log

    # matched-direction sweep (gamma 0.2-20, step 0.2, as in Figure 4)
    nohup python -u rerun_leiden_hybrid_r2.py --configs HYB-T1-undir \\
        > JOI_R2/leiden_hybrid.log 2>&1 &
"""

import argparse
import gc
import os
import resource
import sys
import time
from multiprocessing import Pool

import igraph as ig
import pandas as pd

sys.path.insert(0, ".")
from rerun_leiden_joi import (  # noqa: E402
    PHYSICS_FOS, get_cluster_score, load_field_edges, load_fos_names,
    load_paperfielddict, normNodesplitNetwork_BC_CC_DCT1,
    normNodesplitNetwork_BC_CC_DCT2,
)

R2_DIR = "./JOI_R2"
OUT_DIR = os.path.join(R2_DIR, "Cluster_out_Leiden_hybrid")
RESULT_TSV = os.path.join(R2_DIR, "results_leiden_hybrid.tsv")
PEAK_TSV = os.path.join(R2_DIR, "results_peak_memory.tsv")

T1_BAL = [1 / 3, 1 / 3, 1 / 3]        # DC, citing (CC), cited (BC)
T2_BAL = [0, 1 / 3, 1 / 3, 1 / 3]     # -, citing (CC), cited (BC), pseudo (DC)

# label, builder, r_layers, directed
CONFIGS = {
    "HYB-T1":       ("T1", T1_BAL, True),
    "HYB-T1-undir": ("T1u", T1_BAL, False),
    "HYB-T2":       ("T2", T2_BAL, False),
    # constructions of the DC-only and BC-CC experiments, for the memory table
    "DC-T1":        ("T1", [1, 0, 0], True),
    "DC-T2":        ("T2", [0, 0, 0, 1], False),
    "BC-CC":        ("T1", [0, 0.5, 0.5], False),
}


def build(edges, kind, r_layers, zd):
    if kind == "T2":
        return normNodesplitNetwork_BC_CC_DCT2(edges, r_layers, drop_zero=zd)
    wel = normNodesplitNetwork_BC_CC_DCT1(edges, r_layers, drop_zero=zd)
    if kind == "T1u":
        # keep layer edges in the direction clustering -> layer node only;
        # direct citations (clustering -> clustering) keep both directions
        wel = [e for e in wel if e[0] % 10 == 0]
    return wel


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


# globals inherited by the pool workers through fork
_G = None
_ARGS = None


def _score(res):
    return get_cluster_score(_G, *_ARGS, res)


def make_graph(edges, field, label, zd):
    kind, r_layers, directed = CONFIGS[label]
    t0 = time.time()
    wel = build(edges, kind, r_layers, bool(zd))
    G = ig.Graph.TupleList(wel, directed=directed, weights=True)
    del wel
    G = G.connected_components(mode="weak").giant()
    gc.collect()
    build_s = time.time() - t0
    papers = sum(1 for v in G.vs["name"] if v % 10 == 0)
    print(f"[{field}] {label} directed={directed} nodes={G.vcount():,} "
          f"edges={G.ecount():,} papers={papers:,} ({build_s:.0f}s)",
          flush=True)
    return G, r_layers, build_s


def sweep_one(edges, field, label, args, pfd, nproc, gammas):
    global _G, _ARGS
    G, r_layers, _ = make_graph(edges, field, label, args.zero_drop)
    _G = G
    _ARGS = (label, field, r_layers, args.zero_drop, pfd, args.out_dir)
    t0 = time.time()
    # Move every live object of the parent (edges of all fields, labels) to
    # the permanent generation before forking. Otherwise the cyclic GC in
    # each worker touches their headers and copies those pages into the
    # worker (copy-on-write), about 13 GB per worker on Sociology.
    gc.collect()
    gc.freeze()
    try:
        with Pool(processes=nproc) as pool:
            res = pool.map(_score, gammas, chunksize=1)
    finally:
        gc.unfreeze()
    print(f"    {len(gammas)} resolutions in {time.time()-t0:.0f}s",
          flush=True)
    _G = _ARGS = None
    del G
    return res


def peak_one(edges, field, label, args, pfd):
    """
    Build and cluster in a forked child, and read that child's own peak RSS
    from wait4. ru_maxrss is a high-water mark, so measuring every
    construction in one process would report the largest so far; a child per
    construction gives each its own peak. Pages inherited from the parent
    (the loaded edges and labels) count towards it, as they would in a
    standalone run.
    """
    import json
    tmp = os.path.join(R2_DIR, f".peak_{os.getpid()}.json")
    pid = os.fork()
    if pid == 0:
        try:
            G, r_layers, build_s = make_graph(edges, field, label,
                                              args.zero_drop)
            after_build = peak_gb()
            t0 = time.time()
            r = get_cluster_score(G, label, field, r_layers, args.zero_drop,
                                  pfd, args.out_dir, args.gamma)
            r.update({"nodes": G.vcount(), "edges": G.ecount(),
                      "build_s": build_s, "leiden_s": time.time() - t0,
                      "peak_rss_gb_after_build": after_build})
            with open(tmp, "w") as f:
                json.dump(r, f)
        finally:
            os._exit(0)
    _, status, ru = os.wait4(pid, 0)
    import json
    with open(tmp) as f:
        r = json.load(f)
    os.remove(tmp)
    r["peak_rss_gb"] = ru.ru_maxrss / 1024 ** 2   # Linux reports kB
    print(f"    gamma={args.gamma}: Leiden {r['leiden_s']:.0f}s, "
          f"peak RSS {r['peak_rss_gb']:.1f} GB "
          f"(after build {r['peak_rss_gb_after_build']:.1f} GB)", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--configs", nargs="*",
                    default=["HYB-T1", "HYB-T1-undir", "HYB-T2"])
    ap.add_argument("--zero-drop", type=int, default=1)
    ap.add_argument("--gamma-step", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=4.0,
                    help="resolution used with --peak-only")
    ap.add_argument("--peak-only", action="store_true")
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--nproc-physics", type=int, default=3)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default=None)
    args = ap.parse_args()

    bad = [c for c in args.configs if c not in CONFIGS]
    if bad:
        sys.exit(f"unknown configs: {bad}; choose from {list(CONFIGS)}")
    os.makedirs(args.out_dir, exist_ok=True)
    result = args.result or (PEAK_TSV if args.peak_only else RESULT_TSV)

    n = int(round(20.0 / args.gamma_step))
    gammas = [round(args.gamma_step * i, 4) for i in range(1, n + 1)]

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    target = ([name2id[f] for f in args.fields] if args.fields
              else [144024400, 41008148, 162324750, 192562407, 33923547,
                    121332964])

    print("loading L2 labels ...", flush=True)
    pfd = load_paperfielddict()
    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    print(f"peak RSS after loading: {peak_gb():.1f} GB", flush=True)

    rows = []
    for fos in target:
        field = fos_names[fos]
        edges = field_edges[fos]
        nproc = args.nproc_physics if fos == PHYSICS_FOS else args.nproc
        for label in args.configs:
            if args.peak_only:
                rows.append(peak_one(edges, field, label, args, pfd))
            else:
                rows += sweep_one(edges, field, label, args, pfd, nproc,
                                  gammas)
            pd.DataFrame(rows).to_csv(result, sep="\t", index=False)
            gc.collect()
        field_edges[fos] = None
        gc.collect()
    print(f"\nwrote {result}", flush=True)


if __name__ == "__main__":
    main()
