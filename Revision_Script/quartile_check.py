#!/usr/bin/env python3
"""
What the citation quartiles of Figure 7 / Table R1 actually contain.

Reproduces the binning of 04_NMI_TEST_BY_METADATA_CALCULATE.ipynb exactly:
  IF_PCT = rank(pct=True) of InFieldCitationCounts within each L0 field
  (ties averaged), bins [0, .25), [.25, .5), [.5, .75), [.75, 1.0)
and reports, for the papers that were actually evaluated (clustered papers
carrying a Level 2 label), how large each bin is and what citation counts it
spans. It also checks two things the binning implies:
  * IF_PCT == 1.0 falls outside every bin (upper bounds are exclusive);
  * a clustered paper absent from MAG_L0CitationCounts.tsv falls in no bin
    (this happens if the count file lists only papers cited at least once).

Usage
-----
    python quartile_check.py --clu-glob "./fastnvme01/Cluster_out/*DC-T1*{field}*.clu"
The glob is formatted with each field name; one .clu per field is enough,
since every construction clusters the same papers.
"""

import argparse
import glob
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

COUNTS = "./Processed_data/MAG_L0CitationCounts.tsv"
FIELDS = ["Sociology", "Computer science", "Economics",
          "Materials science", "Mathematics", "Physics"]
BOUNDS = [0, 0.25, 0.5, 0.75, 1.0]
NAMES = ["Q4 (least cited)", "Q3", "Q2", "Q1 (most cited)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clu-glob", required=True,
                    help='e.g. "./fastnvme01/Cluster_out/*DC-T1*{field}*.clu"')
    ap.add_argument("--fields", nargs="*", default=FIELDS)
    args = ap.parse_args()

    from run_sign_joi import load_fos_names
    import importlib.util
    import types
    for mod in ("leidenalg", "igraph"):
        if mod not in sys.modules and importlib.util.find_spec(mod) is None:
            sys.modules[mod] = types.ModuleType(mod)
    from rerun_leiden_joi import load_paperfielddict

    name2id = {v: k for k, v in load_fos_names().items()}
    pfd = load_paperfielddict()
    df = pd.read_csv(COUNTS, sep="\t")
    df["IF_PCT"] = df.groupby("L0Field")["InFieldCitationCounts"].rank(pct=True)

    rows = []
    for field in args.fields:
        files = sorted(glob.glob(args.clu_glob.format(field=field)))
        if not files:
            print(f"[{field}] no .clu matched", flush=True)
            continue
        clu = pd.read_csv(files[0], sep="\t", header=None,
                          names=["PaperId", "ClusterNum"])
        ev = set(clu["PaperId"]) & set(pfd)
        sub = df[df["L0Field"] == name2id[field]]
        print(f"\n[{field}] using {files[0]}")
        print(f"  count file: {len(sub):,} papers, "
              f"zero-cited {(sub.InFieldCitationCounts == 0).mean():.1%}, "
              f"IF_PCT == 1.0 (in no bin): {(sub.IF_PCT >= 1.0).sum():,}")
        e = sub[sub.PaperId.isin(ev)]
        missing = len(ev) - len(e)
        print(f"  evaluated papers: {len(ev):,}; absent from the count file "
              f"(in no bin): {missing:,} ({missing / len(ev):.1%})")
        for lb, ub, nm in zip(BOUNDS[:-1], BOUNDS[1:], NAMES):
            q = e[(e.IF_PCT >= lb) & (e.IF_PCT < ub)]
            c = q.InFieldCitationCounts
            print(f"  {nm:<17} n={len(q):>9,} ({len(q) / len(ev):6.1%})  "
                  f"citations {c.min() if len(c) else '-'}"
                  f"-{c.max() if len(c) else '-'}")
            rows.append({"field": field, "quartile": nm, "n": len(q),
                         "share_of_evaluated": len(q) / len(ev),
                         "cite_min": c.min() if len(c) else np.nan,
                         "cite_max": c.max() if len(c) else np.nan})
        rows.append({"field": field, "quartile": "no bin",
                     "n": missing + int((e.IF_PCT >= 1.0).sum()),
                     "share_of_evaluated":
                         (missing + int((e.IF_PCT >= 1.0).sum())) / len(ev)})
    import os
    os.makedirs("./JOI_R2", exist_ok=True)
    pd.DataFrame(rows).to_csv("./JOI_R2/quartile_check.tsv", sep="\t",
                              index=False)
    print("\nwrote ./JOI_R2/quartile_check.tsv")


if __name__ == "__main__":
    main()
