#!/usr/bin/env python3
"""
Co-clustering fraction: what share of same-field citation pairs land in the
same cluster, as a function of granularity, for DC-T1 and DC-T2.

Rewrite of the original notebook loop (./Cluster_out, calc_granularity_clusters
via groupby().apply(list)) against the rerun .clu files, four changes:

  1. granularity from value_counts() sizes, not a materialized list of PaperId
     lists per cluster (same result, no groupby().apply(list))
  2. the two cluster-id lookups use pandas merge instead of two dict .map()
     calls built from a fresh Series each time
  3. the citing/cited-same-field filter on df_neighbor is done once per field,
     outside the gamma loop, not recomputed every iteration
  4. (field, method, gamma) triples are handed out over a process pool
     (imap_unordered), so one slow file does not block the others

.clu files already contain only clustering (paper) nodes, so
calc_granularity_clusters-style sizing needs no change on that count.

Usage
-----
    python cocluster_fraction.py --clu-dir ./Cluster_out_JOI_R1 \\
        --neighbor ./df_neighbor.parquet --nproc 24
"""

import argparse
import csv
import glob
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

PATTERN = re.compile(
    r"^(?P<net>DC-T1-undir|DC-T1|DC-T2)_(?P<field>.+?)_r_(?P<r>[\d._]+?)"
    r"(?:_zd(?P<zd>[01]))?_(?P<res>[\d.]+)\.clu$")

# filled in the parent, inherited by workers through fork
NEIGHBOR_BY_FIELD = None   # field -> DataFrame[CitingId, CitedId], same-field pairs only


def load_neighbor(path, fields, fos_ids):
    """
    fos_ids: field name -> FOS id. df_neighbor's FOSCiting/FOSCited columns
    hold FOS ids (as in the original notebook, which filtered with
    df_neighbor["FOSCiting"]==TargetFOSList[FosIdx]), not field name strings.
    """
    if path.endswith(".parquet"):
        df = pd.read_parquet(path, columns=["CitingId", "CitedId",
                                            "FOSCiting", "FOSCited"])
    else:
        df = pd.read_csv(path, sep="\t")
    out = {}
    for f in fields:
        fid = fos_ids[f]
        sub = df[(df["FOSCiting"] == fid) & (df["FOSCited"] == fid)]
        out[f] = sub[["CitingId", "CitedId"]].reset_index(drop=True)
    return out


def build_neighbor_from_reference(path, fields, fos_ids):
    """
    Build the same-field citation pairs directly from the raw reference file,
    the way the original notebook did: read the whole table with pandas
    (df_neighbor = pd.read_csv(path, sep="\t")), then filter. This needs the
    file to fit in memory alongside pandas' overhead; on a 755 GB box that is
    not a concern for a table of a few integer columns.
    """
    print("  reading full reference table (pandas) ...", flush=True)
    df = pd.read_csv(path, sep="\t")
    print(f"  loaded {len(df):,} rows, columns: {list(df.columns)}", flush=True)

    cols = list(df.columns)
    citing_id, fos_citing, cited_id, fos_cited = cols[0], cols[1], cols[2], cols[3]

    wanted = {fos_ids[f] for f in fields}
    id_to_field = {fos_ids[f]: f for f in fields}
    same_field = df[df[fos_citing] == df[fos_cited]]
    same_field = same_field[same_field[fos_citing].isin(wanted)]

    out = {}
    for fid, sub in same_field.groupby(fos_citing):
        f = id_to_field[int(fid)]
        out[f] = sub[[citing_id, cited_id]].rename(
            columns={citing_id: "CitingId", cited_id: "CitedId"}
        ).reset_index(drop=True)
    for f in fields:
        if f not in out:
            out[f] = pd.DataFrame(columns=["CitingId", "CitedId"])
        print(f"  {f:>18}: {len(out[f]):,} same-field citation pairs", flush=True)
    return out


def granularity_and_coclustering(path, field):
    clu = pd.read_csv(path, sep="\t", header=None,
                      names=["PaperId", "ClusterId"])

    sizes = clu["ClusterId"].value_counts().values.astype(np.int64)
    n = sizes.sum()
    granularity = float(n / (sizes.astype(float) ** 2).sum())

    nb = NEIGHBOR_BY_FIELD[field]
    idx = clu.set_index("PaperId")["ClusterId"]
    merged = nb.merge(idx.rename("citing_cluster"),
                      left_on="CitingId", right_index=True, how="inner") \
              .merge(idx.rename("cited_cluster"),
                      left_on="CitedId", right_index=True, how="inner")

    num_same = int((merged["citing_cluster"] == merged["cited_cluster"]).sum())
    num_notsame = len(merged) - num_same

    return granularity, num_same, num_notsame, n, len(sizes)


def score_file(path):
    m = PATTERN.match(os.path.basename(path))
    if not m:
        return None
    field = m["field"]
    gran, num_same, num_notsame, n_papers, n_clusters = \
        granularity_and_coclustering(path, field)
    denom = num_same + num_notsame
    return {
        "net_type": m["net"], "field_name": field,
        "zero_drop": int(m["zd"]) if m["zd"] else -1,
        "resolution": float(m["res"]),
        "granularity": gran,
        "num_same": num_same, "num_notsame": num_notsame,
        "num_same_fraction": num_same / denom if denom else np.nan,
        "n_pairs_evaluated": denom,
        "n_papers": n_papers, "n_clusters": n_clusters,
    }


def main():
    global NEIGHBOR_BY_FIELD

    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-dir", default="./Cluster_out_JOI_R1")
    ap.add_argument("--neighbor", default=None,
                    help="pre-built citation pairs with FOSCiting/FOSCited "
                         "columns holding FOS ids (.tsv or .parquet). If "
                         "omitted, pairs are built from --raw-reference.")
    ap.add_argument("--raw-reference",
                    default="./fastnvme01//MAG_ALLReferenceL0FieldMerged.tsv",
                    help="the ~956M-row reference file to scan when "
                         "--neighbor is not given (same file used by "
                         "load_field_edges elsewhere in this pipeline)")
    ap.add_argument("--fos-file", default="./MAG_dataset/advanced/FieldsOfStudy.txt",
                    help="used to map field names to FOS ids")
    ap.add_argument("--save-neighbor", default=None,
                    help="if building from --raw-reference, also save the "
                         "resulting pairs here (one .tsv per field, suffixed "
                         "by field name) so future runs can use --neighbor")
    ap.add_argument("--methods", nargs="*", default=["DC-T1", "DC-T2"],
                    help="default matches the original figure's condition: "
                         "DC-T1 (directed) and DC-T2 (undirected, its only "
                         "form). Pass DC-T1-undir explicitly if needed.")
    ap.add_argument("--fields", nargs="*", default=None)
    ap.add_argument("--zd", type=int, default=1,
                    help="zero_drop filter; default 1 (zero-weight edges "
                         "removed), matching the rerun's main condition.")
    ap.add_argument("--no-zd-filter", action="store_true",
                    help="disable the --zd filter and keep all zero_drop "
                         "values found (e.g. to compare zd=0 vs zd=1)")
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--out", default="./results_JOI_R1_cocluster.tsv")
    args = ap.parse_args()

    paths = []
    for p in sorted(glob.glob(os.path.join(args.clu_dir, "*.clu"))):
        m = PATTERN.match(os.path.basename(p))
        if not m or m["net"] not in args.methods:
            continue
        if args.fields and m["field"] not in args.fields:
            continue
        if (not args.no_zd_filter) and (not m["zd"] or int(m["zd"]) != args.zd):
            continue
        paths.append(p)
    if not paths:
        sys.exit("no matching .clu files")
    fields = sorted({PATTERN.match(os.path.basename(p))["field"] for p in paths})
    print(f"{len(paths):,} files, methods {args.methods}, fields {fields}",
          flush=True)

    from gcc_test import load_fos_names
    fos_names = load_fos_names()
    name2id = {v: k for k, v in fos_names.items()}
    missing = [f for f in fields if f not in name2id]
    if missing:
        sys.exit(f"field name(s) not found in {args.fos_file}: {missing}")

    if args.neighbor:
        print(f"loading neighbor pairs from {args.neighbor} ...", flush=True)
        NEIGHBOR_BY_FIELD = load_neighbor(args.neighbor, fields, name2id)
    else:
        print(f"building neighbor pairs from {args.raw_reference} ...",
              flush=True)
        NEIGHBOR_BY_FIELD = build_neighbor_from_reference(
            args.raw_reference, fields, name2id)  # pandas full-table read
        if args.save_neighbor:
            base, ext = os.path.splitext(args.save_neighbor)
            for f in fields:
                out_path = f"{base}_{f.replace(' ', '_')}{ext or '.tsv'}"
                NEIGHBOR_BY_FIELD[f].to_csv(out_path, sep="\t", index=False)
                print(f"  saved {out_path}", flush=True)
    for f in fields:
        print(f"  {f:>18}: {len(NEIGHBOR_BY_FIELD[f]):,} same-field citation pairs",
              flush=True)

    paths.sort(key=lambda p: -os.path.getsize(p))
    rows, t0 = [], time.time()
    with Pool(processes=args.nproc) as pool:
        for n, r in enumerate(pool.imap_unordered(score_file, paths,
                                                   chunksize=1), 1):
            if r:
                rows.append(r)
            if n % 25 == 0 or n == len(paths):
                el = time.time() - t0
                print(f"  {n:,}/{len(paths):,}  {el/60:.0f}m elapsed, "
                      f"~{el/n*(len(paths)-n)/60:.0f}m left", flush=True)
                pd.DataFrame(rows).sort_values(
                    ["field_name", "net_type", "resolution"]
                ).to_csv(args.out, sep="\t", index=False)

    df = pd.DataFrame(rows).sort_values(["field_name", "net_type", "resolution"])
    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out} ({len(df):,} rows, {(time.time()-t0)/60:.0f}m total)")


if __name__ == "__main__":
    main()
