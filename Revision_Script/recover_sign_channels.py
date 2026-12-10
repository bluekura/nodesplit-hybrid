#!/usr/bin/env python3
"""
Recover the results of a run_sign_channels.py run that stopped before writing
its tables (the agreement step needs scikit-learn).

  * performance rows (method, seed, hop, k, granularity, label NMI) are read
    back from the log, where every partition was printed;
  * agreement between methods is computed from the saved .clu files, with the
    same pairs as run_sign_channels.py.

No clustering is repeated.

Usage
-----
    pip install scikit-learn
    python recover_sign_channels.py --log JOI_R2/sign_channel_Sociology.log \\
        --field Sociology
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

CLU_DIR = "./JOI_R2/Cluster_out_SIGN_CHANNEL"

PART = re.compile(r"^\s+(\S+)\s+s=(\d+) hop=(\d+) k=\s*(\d+) G=(\S+) "
                  r"NMI=(\S+) \((\d+)s\)")
ZERO = re.compile(r"seed=(\d+) (\S+)\s+[\d,]+ nodes [\d,]+ directed edges, "
                  r"no signal for ([\d,]+) papers")
CROSS = re.compile(r"seed=(\d+) hop=(\d+): cross-layer share of SUM (\S+)")
IDENT = re.compile(r"seed=(\d+) hop-2 identity .*max rel. error (\S+)")


def read_log(path, field):
    perf, extra = [], []
    for line in open(path):
        m = PART.match(line)
        if m:
            name, s, h, k, g, nmi, sec = m.groups()
            perf.append({"field": field, "method": name, "feat_seed": int(s),
                         "hop": int(h), "k": int(k), "granularity": float(g),
                         "nmi": float(nmi), "kmeans_s": int(sec)})
            continue
        for pat, kind in ((ZERO, "zero_rows"), (CROSS, "cross_path_norm"),
                          (IDENT, "hop2_identity_error")):
            m = pat.search(line)
            if m:
                g = m.groups()
                if kind == "zero_rows":
                    extra.append({"field": field, "kind": kind,
                                  "feat_seed": int(g[0]), "method": g[1],
                                  "value": int(g[2].replace(",", ""))})
                elif kind == "cross_path_norm":
                    extra.append({"field": field, "kind": kind,
                                  "feat_seed": int(g[0]), "hop": int(g[1]),
                                  "value": float(g[2])})
                else:
                    extra.append({"field": field, "kind": kind,
                                  "feat_seed": int(g[0]),
                                  "value": float(g[1])})
    return perf, extra


def load_clu(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["p", "c"])
    return df.sort_values("p")["c"].to_numpy(), df["p"].sort_values().to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--clu-dir", default=CLU_DIR)
    ap.add_argument("--out-prefix", default="./JOI_R2/results_sign_channel")
    ap.add_argument("--agreement-only", action="store_true",
                    help="skip re-reading the log")
    args = ap.parse_args()

    if not args.agreement_only:
        perf, extra = read_log(args.log, args.field)
        pd.DataFrame(perf).to_csv(f"{args.out_prefix}_{args.field}.tsv",
                                  sep="\t", index=False)
        pd.DataFrame(extra).to_csv(f"{args.out_prefix}_{args.field}_diag.tsv",
                                   sep="\t", index=False)
        print(f"{len(perf)} partitions read from the log")

    # SIGNCH_{name}_{field}_{wtag}_hop{H}_k{k}_fd{d}_s{seed}.clu
    pat = re.compile(r"SIGNCH_([A-Z]+)_" + re.escape(args.field)
                     + r"_(a[\d.]+_b[\d.]+_t[\d.]+)_hop(\d+)_k(\d+)_fd(\d+)"
                     r"_s(\d+)\.clu$")
    files = {}
    for f in glob.glob(os.path.join(args.clu_dir, "SIGNCH_*.clu")):
        m = pat.search(os.path.basename(f))
        if m:
            name, wtag, h, k, _, s = m.groups()
            files[(name, int(s), int(h), int(k))] = (f, wtag)
    if not files:
        raise SystemExit("no .clu files matched")
    names_all = sorted({k[0] for k in files})
    seeds = sorted({k[1] for k in files})
    hops = sorted({k[2] for k in files})
    ks = sorted({k[3] for k in files})
    order = ["SUM", "CONCAT", "CC", "BC", "DC", "RAW"]
    names = [n for n in order if n in names_all]
    s0 = seeds[0]
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append(((a, s0), (b, s0), f"{a} vs {b}"))
    for s1 in seeds[1:]:
        for a in names:
            pairs.append(((a, s0), (a, s1), f"{a} s{s0} vs s{s1}"))
        # different method AND different features: the fair counterpart of
        # the same-method seed pairs (same-seed method pairs share X)
        for a, b in (("SUM", "CONCAT"), ("CONCAT", "SUM"), ("SUM", "RAW"),
                     ("CONCAT", "RAW")):
            if a in names and b in names:
                pairs.append(((a, s0), (b, s1), f"{a} s{s0} vs {b} s{s1}"))

    cache = {}

    def get(key):
        if key not in cache:
            lab, papers = load_clu(files[key][0])
            cache[key] = (lab, papers)
        return cache[key]

    rows = []
    for H in hops:
        for k in ks:
            for (n1, f1), (n2, f2), tag in pairs:
                a, b = (n1, f1, H, k), (n2, f2, H, k)
                if a not in files or b not in files:
                    continue
                (x, px), (y, py) = get(a), get(b)
                if not np.array_equal(px, py):
                    raise SystemExit(f"paper sets differ for {tag}")
                nmi = normalized_mutual_info_score(x, y)
                ari = adjusted_rand_score(x, y)
                # chance level: the same two cluster-size distributions with
                # the papers of one side shuffled
                rng = np.random.default_rng(0)
                nmi0 = normalized_mutual_info_score(x, rng.permutation(y))
                rows.append({"field": args.field, "weights": files[a][1],
                             "hop": H, "k": k, "pair": tag,
                             "nmi": nmi, "nmi_chance": nmi0,
                             "nmi_above_chance": (nmi - nmi0) / (1 - nmi0),
                             "ari": ari})
                print(f"hop={H} k={k:>6} {tag:<18} NMI={nmi:.4f} "
                      f"(chance {nmi0:.4f}, rescaled "
                      f"{(nmi - nmi0) / (1 - nmi0):.4f}) ARI={ari:.4f}",
                      flush=True)
            cache.clear()
    pd.DataFrame(rows).to_csv(f"{args.out_prefix}_{args.field}_agreement.tsv",
                              sep="\t", index=False)
    print(f"wrote {args.out_prefix}_{args.field}*.tsv")


if __name__ == "__main__":
    main()
