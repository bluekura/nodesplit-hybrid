#!/usr/bin/env python3
"""
Node-split network diagnostics for the JOI revision.

Reports, per method and per field:
  - transformed node / edge counts, by layer
  - giant component size (weak and, for directed graphs, strong)
  - zero-weight edges and nodes that enter only through them
  - number of clustering nodes and of evaluated (labelled) papers
  - clustering-layer strength distribution  <- hub-bias evidence
  - preprocessing time and peak memory

Builder functions are copied verbatim from 01_HybridBC-CC-DC.ipynb (cell 2)
so that the graphs are identical to the ones used for the figures.

Usage
-----
    python inspect_gcc.py                          # all six fields
    python inspect_gcc.py --fields Sociology       # one field
    python inspect_gcc.py --no-physics             # skip Physics (memory)
    python inspect_gcc.py --configs DC-T1 DC-T2 DC-T1-undir

Node type = name % 10
    0 clustering (original paper) | 1 citing (CC) | 2 cited (BC) | 3 pseudo (DC)
"""

import argparse
import csv
import gc
import resource
import sys
import time
from collections import Counter, defaultdict

import igraph as ig
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# paths (same as the notebook)
# ---------------------------------------------------------------------------
FOS_DATAFILE = "./MAG_dataset/advanced/FieldsOfStudy.txt"
PAPER_L2_FILE = "./fastnvme01//MAG_PaperFieldL2_MAX.txt"
REFERENCE_FILE = "./fastnvme01//MAG_ALLReferenceL0FieldMerged.tsv"
REFERENCE_NROWS = 956198971  # hard coded in the notebook for the progress bar

DEFAULT_FOS = [144024400, 41008148, 162324750, 192562407, 33923547, 121332964]
PHYSICS_FOS = 121332964

LAYER_NAME = {0: "clustering", 1: "citing", 2: "cited", 3: "pseudo"}


# ===========================================================================
# builders (verbatim from the notebook)
# ===========================================================================
def genRawNodesplitNetwork_BC_CC(raw_edgelist):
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
        res_edgelist.append((clustering_node_cited, citing_node))
        res_edgelist.append((clustering_node_citing, cited_node))
    return res_edgelist, sumweight_per_layer


def normNodesplitNetwork_BC_CC(raw_edgelist, r_layerslist=[0, 0.5, 0.5]):
    res_edgelist, strengthdict = genRawNodesplitNetwork_BC_CC(raw_edgelist)
    res_weighed_edgelist = []
    for edge in res_edgelist:
        target_layer = edge[1] % 10
        weight = 1 / strengthdict[edge[0]][target_layer] * r_layerslist[target_layer]
        if weight == 0:
            continue
        res_weighed_edgelist.append((edge[0], edge[1], weight))
    return res_weighed_edgelist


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


def normNodesplitNetwork_BC_CC_DCT1(raw_edgelist, r_layerslist=[1 / 3, 1 / 3, 1 / 3]):
    res_edgelist, strengthdict = genRawNodesplitNetwork_BC_CC_DCT1(raw_edgelist)
    res_weighed_edgelist = []
    for edge in res_edgelist:
        target_layer = edge[1] % 10
        weight = 1 / strengthdict[edge[0]][target_layer] * r_layerslist[target_layer]
        res_weighed_edgelist.append((edge[0], edge[1], weight))
        if edge[0] % 10 != 0:
            print("error!")
        if target_layer == 0:
            weight = 1 / strengthdict[edge[1]][target_layer] * r_layerslist[target_layer]
        else:
            pass
        res_weighed_edgelist.append((edge[1], edge[0], weight))
    return res_weighed_edgelist  # directed weighted network, unlike the others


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


def normNodesplitNetwork_BC_CC_DCT2(raw_edgelist, r_layerslist=[0, 1 / 3, 1 / 3, 1 / 3]):
    res_edgelist, strengthdict = genRawNodesplitNetwork_BC_CC_DCT2(raw_edgelist)
    res_weighed_edgelist = []
    for edge in res_edgelist:
        target_layer = edge[1] % 10
        weight = 1 / strengthdict[edge[0]][target_layer] * r_layerslist[target_layer]
        res_weighed_edgelist.append((edge[0], edge[1], weight))
    return res_weighed_edgelist


BUILDERS = {
    "BC_CC": normNodesplitNetwork_BC_CC,
    "DCT1": normNodesplitNetwork_BC_CC_DCT1,
    "DCT2": normNodesplitNetwork_BC_CC_DCT2,
}

# label, builder, r_layers, directed
# DC-T1-undir is the matched-condition run asked for by reviewer 2 (point 1).
CONFIGS = [
    ("NS-CC",         "BC_CC", [0, 1, 0],                False),
    ("NS-BC",         "BC_CC", [0, 0, 1],                False),
    ("NS-BC-CC",      "BC_CC", [0, 1 / 2, 1 / 2],        False),
    ("DC-T1",         "DCT1",  [1, 0, 0],                True),
    ("DC-T1-undir",   "DCT1",  [1, 0, 0],                False),
    ("DC-T2",         "DCT2",  [0, 0, 0, 1],             False),
    ("BC-CC-DC-T1",   "DCT1",  [1 / 3, 1 / 3, 1 / 3],    True),
    ("BC-CC-DC-T2",   "DCT2",  [0, 1 / 3, 1 / 3, 1 / 3], False),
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
    wanted = set(str(f) for f in target_fos)
    d = defaultdict(list)
    with open(REFERENCE_FILE, "r") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for n, row in enumerate(reader):
            if row[1] == row[3] and row[1] in wanted:
                d[int(row[1])].append((int(row[0]), int(row[2])))
            if n % 50_000_000 == 0:
                print(f"    ... {n:,} / {REFERENCE_NROWS:,} rows", flush=True)
    return d


def peak_mem_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


# ===========================================================================
# diagnostics
# ===========================================================================
def inspect(weighted_edgelist, directed, label, fosname, r_layers,
            paperfielddict, build_sec):
    t0 = time.time()

    n_edges_raw = len(weighted_edgelist)
    n_zero_w = sum(1 for e in weighted_edgelist if e[2] == 0)

    raw_nodes, nz_nodes = set(), set()
    for u, v, w in weighted_edgelist:
        raw_nodes.add(u)
        raw_nodes.add(v)
        if w != 0:
            nz_nodes.add(u)
            nz_nodes.add(v)
    raw_layer = Counter(n % 10 for n in raw_nodes)
    zero_only = raw_nodes - nz_nodes
    zero_only_layer = Counter(n % 10 for n in zero_only)

    G = ig.Graph.TupleList(weighted_edgelist, directed=directed, weights=True)
    n_nodes_full, n_edges_full = G.vcount(), G.ecount()

    comp_weak = G.connected_components(mode="weak")
    sizes_weak = comp_weak.sizes()
    gcc_weak, n_comp_weak = (max(sizes_weak), len(sizes_weak)) if sizes_weak else (0, 0)

    if directed:
        sizes_strong = G.connected_components(mode="strong").sizes()
        gcc_strong = max(sizes_strong) if sizes_strong else 0
        n_comp_strong = len(sizes_strong)
    else:
        gcc_strong, n_comp_strong = np.nan, np.nan

    G = comp_weak.giant()  # same as the notebook: .components().giant()

    names = np.asarray(G.vs["name"])
    layers = names % 10
    layer_counts = Counter(layers.tolist())
    weights = np.asarray(G.es["weight"])

    idx_clu = np.where(layers == 0)[0]
    clu_names = names[layers == 0]
    labelled = set(paperfielddict)
    n_evaluated = sum(1 for n in clu_names if int(n / 10) in labelled)

    if directed:
        s_out = np.asarray(G.strength(idx_clu, mode="out", weights="weight"))
        s_in = np.asarray(G.strength(idx_clu, mode="in", weights="weight"))
    else:
        s_out = np.asarray(G.strength(idx_clu, mode="all", weights="weight"))
        s_in = s_out

    def stats(a, p):
        if len(a) == 0:
            return {f"{p}_mean": np.nan, f"{p}_std": np.nan,
                    f"{p}_max": np.nan, f"{p}_cv": np.nan}
        m = a.mean()
        return {f"{p}_mean": m, f"{p}_std": a.std(), f"{p}_max": a.max(),
                f"{p}_cv": (a.std() / m) if m else np.nan}

    row = {
        "label": label, "field": fosname, "directed": directed,
        "r_layers": "/".join(f"{x:.4g}" for x in r_layers),
        "edges_raw": n_edges_raw, "edges_zero_w": n_zero_w,
        "zero_w_frac": n_zero_w / n_edges_raw if n_edges_raw else np.nan,
        "nodes_full": n_nodes_full, "edges_full": n_edges_full,
        "n_comp_weak": n_comp_weak, "gcc_weak": gcc_weak,
        "gcc_weak_frac": gcc_weak / n_nodes_full if n_nodes_full else np.nan,
        "n_comp_strong": n_comp_strong, "gcc_strong": gcc_strong,
        "gcc_nodes": G.vcount(), "gcc_edges": G.ecount(),
        "gcc_zero_w_edges": int((weights == 0).sum()),
        "nodes_zero_only": len(zero_only),
        "n_clustering": len(clu_names), "n_evaluated": n_evaluated,
        "build_sec": build_sec, "inspect_sec": time.time() - t0,
        "peak_mem_gb": peak_mem_gb(),
    }
    row.update(stats(s_out, "s_out"))
    row.update(stats(s_in, "s_in"))
    for k in (0, 1, 2, 3):
        row[f"raw_{LAYER_NAME[k]}"] = raw_layer.get(k, 0)
        row[f"gcc_{LAYER_NAME[k]}"] = layer_counts.get(k, 0)
        row[f"zeroonly_{LAYER_NAME[k]}"] = zero_only_layer.get(k, 0)

    strengths = {"in": s_in.astype(np.float32), "out": s_out.astype(np.float32)}
    del G
    gc.collect()
    return row, strengths


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=None,
                    help="field names, e.g. Sociology 'Computer science'")
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--out", default="./gcc_diagnostics.csv")
    ap.add_argument("--strength-out", default="./strength_dist.npz")
    args = ap.parse_args()

    configs = CONFIGS
    if args.configs:
        wanted = set(args.configs)
        configs = [c for c in CONFIGS if c[0] in wanted]
        missing = wanted - {c[0] for c in configs}
        if missing:
            sys.exit(f"unknown configs: {sorted(missing)}")

    print("loading field-of-study names ...", flush=True)
    fos_l0_namedict = load_fos_names()

    target = list(DEFAULT_FOS)
    if args.fields:
        name2id = {v: k for k, v in fos_l0_namedict.items()}
        try:
            target = [name2id[f] for f in args.fields]
        except KeyError as e:
            sys.exit(f"unknown field name: {e}")
    if args.no_physics:
        target = [f for f in target if f != PHYSICS_FOS]

    print("loading L2 paper labels ...", flush=True)
    paperfielddict = load_paperfielddict()
    print(f"  {len(paperfielddict):,} labelled papers", flush=True)

    print("loading citation edges ...", flush=True)
    field_edge_list_dict = load_field_edges(target)
    for f in target:
        print(f"  {fos_l0_namedict[f]:>18}: {len(field_edge_list_dict[f]):,} edges",
              flush=True)

    rows, strength_store = [], {}
    for fos in target:
        fosname = fos_l0_namedict[fos]
        edgelist = field_edge_list_dict[fos]
        for label, bkey, r_layers, directed in configs:
            t0 = time.time()
            wel = BUILDERS[bkey](edgelist, r_layers)
            build_sec = time.time() - t0
            row, strengths = inspect(wel, directed, label, fosname, r_layers,
                                     paperfielddict, build_sec)
            rows.append(row)
            strength_store[f"{fosname}|{label}|in"] = strengths["in"]
            strength_store[f"{fosname}|{label}|out"] = strengths["out"]
            print(f"[{fosname:>18}] {label:<13} "
                  f"gcc={row['gcc_nodes']:>10,}  "
                  f"clu={row['n_clustering']:>9,}  "
                  f"eval={row['n_evaluated']:>9,}  "
                  f"zero_w={row['edges_zero_w']:>10,}  "
                  f"s_in_cv={row['s_in_cv']:.4f}  "
                  f"{row['build_sec']:.0f}s  {row['peak_mem_gb']:.1f}GB",
                  flush=True)
            del wel
            gc.collect()

        pd.DataFrame(rows).to_csv(args.out, index=False)  # checkpoint per field

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    np.savez_compressed(args.strength_out, **strength_store)

    key = ["field", "label", "directed", "gcc_nodes", "gcc_clustering",
           "n_evaluated", "edges_zero_w", "nodes_zero_only", "s_in_cv",
           "s_out_cv", "peak_mem_gb"]
    print("\n" + df[key].to_string(index=False))
    print(f"\nwrote {args.out} and {args.strength_out}")


if __name__ == "__main__":
    main()