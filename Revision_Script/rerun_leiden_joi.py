#!/usr/bin/env python3
"""
JOI revision: DC-only Leiden re-run.

Fixes two things relative to the original notebook:

  1. granularity is computed from clustering (paper) nodes only. The original
     called calc_granularity_clusters on the full Leiden partition, which
     includes citing/cited/pseudo nodes. For DC-T2 those outnumber papers by
     more than 10:1 on Physics, so the x-axis was not comparable across
     methods.

  2. zero-weight edges are optionally dropped at construction. The original
     normNodesplitNetwork_BC_CC_DCT1/DCT2 kept them (only the BC_CC builder
     had the `continue`), which pulled citing/cited nodes into the giant
     component even in DC-only runs. Both settings are run so the revision can
     report that the conclusion does not depend on this.

Conditions covered (see CONFIGS):
    DC-T1  directed      zd0 / zd1
    DC-T1  undirected    zd0 / zd1
    DC-T2  undirected    zd0 / zd1

DC-T2 cannot be run directed: both of its edges point into the pseudo-node, so
k_out(P) = 0 and the directed modularity penalty vanishes identically.

Usage
-----
    nohup python -u rerun_leiden_joi.py > rerun_joi.log 2>&1 &

    python rerun_leiden_joi.py --fields Sociology          # single field
    python rerun_leiden_joi.py --configs DC-T1-undir       # single condition
    python rerun_leiden_joi.py --zero-drop 1               # only the dropped run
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

# ---------------------------------------------------------------------------
FOS_DATAFILE = "./MAG_dataset/advanced/FieldsOfStudy.txt"
PAPER_L2_FILE = "./fastnvme01//MAG_PaperFieldL2_MAX.txt"
REFERENCE_FILE = "./fastnvme01//MAG_ALLReferenceL0FieldMerged.tsv"
REFERENCE_NROWS = 956198971

OUT_DIR = "./Cluster_out_JOI_R1"
RESULT_TSV = "./results_JOI_R1_leiden.tsv"

DEFAULT_FOS = [144024400, 41008148, 162324750, 192562407, 33923547, 121332964]
PHYSICS_FOS = 121332964

# processes per field: Physics graphs are far larger, keep it low
N_PROC_DEFAULT = 10
N_PROC_PHYSICS = 3

GAMMAS = [0.2 * x for x in range(1, 101)]   # 0.2 ... 20.0, unchanged


# ===========================================================================
# builders (from 01_HybridBC-CC-DC.ipynb, with the zero-weight drop optional)
# ===========================================================================
def genRawNodesplitNetwork_BC_CC_DCT1(raw_edgelist):
    numlayer = 3
    res_edgelist = []
    sumweight_per_layer = defaultdict(lambda: [0] * numlayer)
    for edge in raw_edgelist:
        citing_node = edge[0] * 10 + 1
        clustering_node_cited = edge[1] * 10
        cited_node = edge[1] * 10 + 2
        clustering_node_citing = edge[0] * 10
        sumweight_per_layer[clustering_node_cited][1] += 1
        sumweight_per_layer[clustering_node_citing][2] += 1
        sumweight_per_layer[clustering_node_cited][0] += 1
        sumweight_per_layer[clustering_node_citing][0] += 1
        res_edgelist.append((clustering_node_cited, citing_node))
        res_edgelist.append((clustering_node_citing, cited_node))
        res_edgelist.append((clustering_node_citing, clustering_node_cited))
    return res_edgelist, sumweight_per_layer


def normNodesplitNetwork_BC_CC_DCT1(raw_edgelist, r_layerslist, drop_zero=False):
    res_edgelist, strengthdict = genRawNodesplitNetwork_BC_CC_DCT1(raw_edgelist)
    out = []
    for edge in res_edgelist:
        target_layer = edge[1] % 10
        r = r_layerslist[target_layer]
        if drop_zero and r == 0:
            continue
        weight = 1 / strengthdict[edge[0]][target_layer] * r
        if not (drop_zero and weight == 0):
            out.append((edge[0], edge[1], weight))
        if target_layer == 0:
            weight = 1 / strengthdict[edge[1]][target_layer] * r
        if not (drop_zero and weight == 0):
            out.append((edge[1], edge[0], weight))
    return out


def genRawNodesplitNetwork_BC_CC_DCT2(raw_edgelist):
    numlayer = 4
    res_edgelist = []
    sumweight_per_layer = defaultdict(lambda: [0] * numlayer)
    current_dc_index = 0
    for edge in raw_edgelist:
        citing_node = edge[0] * 10 + 1
        clustering_node_cited = edge[1] * 10
        cited_node = edge[1] * 10 + 2
        clustering_node_citing = edge[0] * 10
        pseudo_dc_node = current_dc_index * 10 + 3
        current_dc_index += 1
        res_edgelist.append((clustering_node_cited, citing_node))
        res_edgelist.append((clustering_node_citing, cited_node))
        res_edgelist.append((clustering_node_citing, pseudo_dc_node))
        res_edgelist.append((clustering_node_cited, pseudo_dc_node))
        sumweight_per_layer[clustering_node_cited][1] += 1
        sumweight_per_layer[clustering_node_citing][2] += 1
        sumweight_per_layer[clustering_node_cited][3] += 1
        sumweight_per_layer[clustering_node_citing][3] += 1
    return res_edgelist, sumweight_per_layer


def normNodesplitNetwork_BC_CC_DCT2(raw_edgelist, r_layerslist, drop_zero=False):
    res_edgelist, strengthdict = genRawNodesplitNetwork_BC_CC_DCT2(raw_edgelist)
    out = []
    for edge in res_edgelist:
        target_layer = edge[1] % 10
        r = r_layerslist[target_layer]
        if drop_zero and r == 0:
            continue
        weight = 1 / strengthdict[edge[0]][target_layer] * r
        if drop_zero and weight == 0:
            continue
        out.append((edge[0], edge[1], weight))
    return out


BUILDERS = {"DCT1": normNodesplitNetwork_BC_CC_DCT1,
            "DCT2": normNodesplitNetwork_BC_CC_DCT2}

# label, builder, r_layers, directed
CONFIGS = [
    ("DC-T1",       "DCT1", [1, 0, 0],    True),
    ("DC-T1-undir", "DCT1", [1, 0, 0],    False),
    ("DC-T2",       "DCT2", [0, 0, 0, 1], False),
]


# ===========================================================================
# data loading
# ===========================================================================
def load_fos_names():
    df = pd.read_csv(FOS_DATAFILE, sep="\t", header=None,
                     usecols=[0, 3, 5, 6], quoting=csv.QUOTE_NONE)
    df.columns = ["FieldofStudyId", "FosName", "FosLevel", "PaperCount"]
    return df[df["FosLevel"] == 0].set_index("FieldofStudyId")["FosName"].to_dict()


def load_paperfielddict():
    d = defaultdict(list)
    with open(PAPER_L2_FILE, "r") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            d[int(row[0])].append(int(row[3]))
    return d


def load_field_edges(target_fos):
    wanted = {str(f) for f in target_fos}
    d = defaultdict(list)
    with open(REFERENCE_FILE, "r") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for n, row in enumerate(reader):
            if row[1] == row[3] and row[1] in wanted:
                d[int(row[1])].append((int(row[0]), int(row[2])))
            if n % 100_000_000 == 0:
                print(f"    ... {n:,} / {REFERENCE_NROWS:,}", flush=True)
    return d


# ===========================================================================
# clustering
# ===========================================================================
def calc_granularity_papers(cluster_sizes):
    """G = N / sum_c (S_c)^2, counting clustering (paper) nodes only."""
    total = sum(cluster_sizes)
    denom = sum(s * s for s in cluster_sizes)
    return total / denom if denom else np.nan


def f_out_clusters(clusterdict, filename):
    with open(filename, "w") as f:
        for k, v in clusterdict.items():
            f.write(f"{k}\t{v}\n")


def get_cluster_score(ig_network, header, fosname, r_layers, zd, paperfielddict,
                      out_dir, res):
    part = leidenalg.find_partition(
        ig_network, leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=res, weights="weight")

    # paper nodes only, both for the .clu file and for granularity
    elm2clu = {}
    paper_sizes = defaultdict(int)
    for idx, cluster in enumerate(part):
        for node in cluster:
            name = part.graph.vs[node]["name"]
            if name % 10 == 0:
                elm2clu[int(name / 10)] = idx
                paper_sizes[idx] += 1

    granularity = calc_granularity_papers(list(paper_sizes.values()))
    n_papers = len(elm2clu)
    n_paper_clusters = len(paper_sizes)
    n_all_clusters = len(part)

    common = set(elm2clu) & set(paperfielddict)
    dict1, dict2 = {}, {}
    for i, val in enumerate(common):
        dict1[i] = paperfielddict[val]
        dict2[i] = [elm2clu[val]]
    nmi_sim = sim.nmi(Clustering(elm2clu_dict=dict1),
                      Clustering(elm2clu_dict=dict2))

    r_str = "_".join(format(x, ".2f") for x in r_layers)
    fname = f"{header}_{fosname}_r_{r_str}_zd{zd}_{format(res, '.2f')}.clu"
    f_out_clusters(elm2clu, os.path.join(out_dir, fname))

    return {"net_type": header, "field_name": fosname, "LayerRatio": r_str,
            "zero_drop": zd, "resolution": res,
            "granularity": granularity, "nmi": nmi_sim,
            "n_papers": n_papers, "n_evaluated": len(common),
            "n_paper_clusters": n_paper_clusters,
            "n_all_clusters": n_all_clusters}


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--zero-drop", nargs="*", type=int, default=[0, 1],
                    help="0 = keep zero-weight edges, 1 = drop them")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--result", default=RESULT_TSV)
    ap.add_argument("--nproc", type=int, default=N_PROC_DEFAULT)
    ap.add_argument("--nproc-physics", type=int, default=N_PROC_PHYSICS)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"output dir: {args.out_dir}", flush=True)

    configs = CONFIGS
    if args.configs:
        wanted = set(args.configs)
        configs = [c for c in CONFIGS if c[0] in wanted]
        missing = wanted - {c[0] for c in configs}
        if missing:
            sys.exit(f"unknown configs: {sorted(missing)}")

    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    if args.fields:
        bad = [f for f in args.fields if f not in name2id]
        if bad:
            sys.exit(f"unknown field(s): {bad}")
        target = [name2id[f] for f in args.fields]
    else:
        target = list(DEFAULT_FOS)

    print("loading L2 labels ...", flush=True)
    paperfielddict = load_paperfielddict()
    print(f"  {len(paperfielddict):,} labelled papers", flush=True)

    print("loading citation edges ...", flush=True)
    field_edges = load_field_edges(target)
    for f in target:
        print(f"  {fos_names[f]:>18}: {len(field_edges[f]):,}", flush=True)

    results = []
    for fos in target:
        fosname = fos_names[fos]
        edges = field_edges[fos]
        nproc = args.nproc_physics if fos == PHYSICS_FOS else args.nproc

        for zd in args.zero_drop:
            for label, bkey, r_layers, directed in configs:
                t0 = time.time()
                wel = BUILDERS[bkey](edges, r_layers, drop_zero=bool(zd))
                G = ig.Graph.TupleList(wel, directed=directed, weights=True)
                G = G.connected_components(mode="weak").giant()
                del wel
                gc.collect()
                build_s = time.time() - t0

                n_paper_nodes = sum(1 for v in G.vs if v["name"] % 10 == 0)
                print(f"[{fosname}] {label} zd={zd} directed={directed} "
                      f"gcc={G.vcount():,} edges={G.ecount():,} "
                      f"papers={n_paper_nodes:,} build={build_s:.0f}s "
                      f"nproc={nproc}", flush=True)

                t0 = time.time()
                func = partial(get_cluster_score, G, label, fosname, r_layers,
                               zd, paperfielddict, args.out_dir)
                with Pool(processes=nproc) as pool:
                    res = pool.map(func, GAMMAS)
                results += res
                print(f"    {len(GAMMAS)} resolutions in "
                      f"{time.time()-t0:.0f}s", flush=True)

                pd.DataFrame(results).to_csv(args.result, sep="\t", index=False)
                del G
                gc.collect()

        field_edges[fos] = None
        gc.collect()

    pd.DataFrame(results).to_csv(args.result, sep="\t", index=False)
    print(f"\nwrote {args.result}", flush=True)


if __name__ == "__main__":
    main()