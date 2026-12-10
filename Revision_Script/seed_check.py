#!/usr/bin/env python3
"""
Run-to-run variation of Leiden on the hybrid graphs.

Builds the graph once per construction, runs Leiden at one resolution with
several seeds, and reports label NMI and paper-node granularity per seed. The
spread across seeds tells whether the gap between the rerun and Figure 4
(0.001-0.016 in NMI at equal granularity) is within the randomness of Leiden
or points to a software-version difference.

Usage
-----
    python -u seed_check.py 2>&1 | tee JOI_R2/seed_check.log
    python -u seed_check.py --field Sociology --configs HYB-T2 HYB-T1-undir \\
        --seeds 0 1 2 3 4 --gamma 4.0 --nproc 5
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import leidenalg
import clusim.sim as sim
from clusim.clustering import Clustering

sys.path.insert(0, ".")
from rerun_leiden_joi import (  # noqa: E402
    calc_granularity_papers, load_field_edges, load_fos_names,
    load_paperfielddict,
)
from rerun_leiden_hybrid_r2 import make_graph  # noqa: E402

_G = _PAPER_V = _PAPER_ID = _PFD = None
_GAMMA = None


def prepare(G, pfd):
    """Paper vertices and this field's labels, built before forking."""
    global _PAPER_V, _PAPER_ID, _PFD
    names = np.asarray(G.vs["name"], dtype=np.int64)
    mask = names % 10 == 0
    _PAPER_V = np.nonzero(mask)[0]
    _PAPER_ID = names[mask] // 10
    _PFD = {int(p): pfd[int(p)] for p in _PAPER_ID if int(p) in pfd}


def run_seed(seed):
    t0 = time.time()
    part = leidenalg.find_partition(
        _G, leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=_GAMMA, weights="weight", seed=seed)
    memb = np.asarray(part.membership, dtype=np.int64)[_PAPER_V]
    elm2clu = dict(zip(_PAPER_ID.tolist(), memb.tolist()))
    _, sizes = np.unique(memb, return_counts=True)
    dict1, dict2 = {}, {}
    for i, pid in enumerate(_PFD):
        dict1[i] = _PFD[pid]
        dict2[i] = [elm2clu[pid]]
    nmi = sim.nmi(Clustering(elm2clu_dict=dict1),
                  Clustering(elm2clu_dict=dict2))
    return {"seed": seed, "nmi": nmi,
            "granularity": calc_granularity_papers(sizes.tolist()),
            "n_paper_clusters": len(sizes), "quality": part.quality(),
            "leiden_s": time.time() - t0}


def main():
    global _G, _GAMMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="Sociology")
    ap.add_argument("--configs", nargs="*", default=["HYB-T2", "HYB-T1-undir"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--gamma", type=float, default=4.0)
    ap.add_argument("--zero-drop", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=5)
    ap.add_argument("--result", default="./JOI_R2/results_seed_check.tsv")
    args = ap.parse_args()
    _GAMMA = args.gamma
    os.makedirs(os.path.dirname(args.result), exist_ok=True)

    name2id = {v: k for k, v in load_fos_names().items()}
    fos = name2id[args.field]
    print("loading L2 labels ...", flush=True)
    pfd = load_paperfielddict()
    print("loading citation edges ...", flush=True)
    edges = load_field_edges([fos])[fos]

    rows = []
    for label in args.configs:
        G, _, _ = make_graph(edges, args.field, label, args.zero_drop)
        _G = G
        prepare(G, pfd)
        with Pool(processes=min(args.nproc, len(args.seeds))) as pool:
            res = pool.map(run_seed, args.seeds, chunksize=1)
        for r in res:
            r.update(config=label, field=args.field, gamma=args.gamma)
            rows.append(r)
            print(f"  {label} seed={r['seed']}: NMI={r['nmi']:.4f} "
                  f"G={r['granularity']:.3e} clusters={r['n_paper_clusters']} "
                  f"({r['leiden_s']:.0f}s)", flush=True)
        df = pd.DataFrame([r for r in rows if r["config"] == label])
        print(f"  {label}: NMI mean {df.nmi.mean():.4f}, sd {df.nmi.std():.4f}, "
              f"range {df.nmi.max() - df.nmi.min():.4f}; "
              f"G range {df.granularity.min():.3e}-{df.granularity.max():.3e}",
              flush=True)
        _G = None
        del G
        pd.DataFrame(rows).to_csv(args.result, sep="\t", index=False)
    print(f"wrote {args.result}", flush=True)


if __name__ == "__main__":
    main()
