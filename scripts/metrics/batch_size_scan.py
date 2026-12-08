"""Batch-size scan of the two batched implementations: quality and agreement tables per batch size.

  python scripts/metrics/batch_size_scan.py DS [--k 3.5] [--orders 0 1 ...] [--batch-sizes 1 4 ...] [--force]

Reads the labels of scripts/run/run_batch_size_scan.sh (stage labels) under BB_OUT/labels/DS/ and writes, in
data/batch_size/ of the results folder:

  quality.csv    one row per batch size and input order: the quality columns of data/quality/quality.csv (same code,
                 scripts/metrics/metrics.py), computed on the nvMolKit batched labels, plus `same_partition`: whether
                 bblean batched gave the same clusters at that batch size and order
  agreement.csv  AMI / ARI between two runs on DIFFERENT input orders (same code and subsets as
                 scripts/metrics/agreement.py), per batch size. `pair`:
                   serial_vs_batched   bblean serial on order a against batched on order b, every a != b
                   batched_vs_batched  batched on order a against batched on order b, every a < b
                 The floor (bblean serial against itself) is in data/quality/agreement.csv.

A row that is already in a table is kept; --force recomputes all. GPU for the quality metrics and AMI / ARI.
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common import paths as P  # noqa: E402
from scripts.common.implementations import label_folder  # noqa: E402
from scripts.common.partitions import same_partition  # noqa: E402
from scripts.metrics import agreement as A  # noqa: E402
from scripts.metrics import metrics as M  # noqa: E402

QKEY = ["dataset", "k", "batch_size", "seed"]
AKEY = ["dataset", "k", "batch_size", "pair", "order_a", "order_b", "subset"]
ACOLS = AKEY + ["ami", "ari", "n_molecules", "clusters_a", "clusters_b"]


def write(df, path, key):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.sort_values(key).to_csv(tmp, index=False)
    os.replace(tmp, path)


def labels(ds, impl, k, seed, batch_size=None):
    kw = {} if batch_size is None else dict(batch_size=batch_size)
    return P.label_path(ds, label_folder(impl, **kw), k, seed)


def quality(ds, k, orders, batch_sizes, force):
    out = P.BATCH_SIZE / "quality.csv"
    old = pd.read_csv(out) if out.exists() and not force else pd.DataFrame()
    rows = old.to_dict("records")
    done = {(r["dataset"], r["k"], r["batch_size"], r["seed"]) for r in rows}
    ctx = None
    for b in batch_sizes:
        for s in orders:
            if (ds, k, b, s) in done:
                continue
            nv, bb = labels(ds, "nvmolkit_batched", k, s, b), labels(ds, "bblean_batched", k, s, b)
            lab, info = M.load_labels(nv)
            if lab is None or not bb.exists():
                print(f"{ds} batch {b} order {s}: missing {nv if lab is None else bb}, skipped", flush=True)
                continue
            assert info.get("batch_size") == b, (nv, info.get("batch_size"))
            ctx = ctx or M.load_context(ds)
            row, _ = M.evaluate(ctx, lab, info)
            for c in ("metrics_seconds", "gpu_seconds", "external_seconds", "seconds"):
                row.pop(c, None)  # bookkeeping; times are in timings.csv
            same = bool(same_partition(lab, np.load(bb)))
            rows.append(dict(dataset=ds, k=k, batch_size=b, seed=s, same_partition=same, **row))
            write(pd.DataFrame(rows), out, QKEY)
            print(f"{ds} batch {b} order {s}: clusters {row['clusters']} isim {row['isim']:.4f} "
                  f"scaf_ami {row['scaf_ami']:.4f} same as bblean batched: {same}", flush=True)
    return rows


def agreement(ds, k, orders, batch_sizes, force):
    out = P.BATCH_SIZE / "agreement.csv"
    old = pd.read_csv(out) if out.exists() and not force else pd.DataFrame(columns=ACOLS)
    rows = old.to_dict("records")
    done = {tuple(r[c] for c in AKEY[:6]) for r in rows}
    serial = {s: np.load(f).ravel() for s in orders if (f := labels(ds, "bblean_serial", k, s)).exists()}
    for b in batch_sizes:
        batched = {s: np.load(f).ravel() for s in orders if (f := labels(ds, "nvmolkit_batched", k, s, b)).exists()}
        jobs = [("serial_vs_batched", a, c) for a in serial for c in batched if a != c]
        jobs += [("batched_vs_batched", a, c) for a, c in itertools.combinations(batched, 2)]
        new = 0
        for pair, sa, sb in jobs:
            if (ds, k, b, pair, sa, sb) in done:
                continue
            sym = pair == "batched_vs_batched"
            res = A.pair_rows(batched[sa] if sym else serial[sa], batched[sb], symmetric=sym)
            rows += [dict(dataset=ds, k=k, batch_size=b, pair=pair, order_a=sa, order_b=sb, subset=sub, **m)
                     for sub, m in res.items()]
            new += 1
        if new:
            write(pd.DataFrame(rows, columns=ACOLS), out, AKEY)
            d = pd.DataFrame(rows)
            d = d[(d.batch_size == b) & (d.subset == "all")].groupby("pair").ami.mean()
            print(f"{ds} batch {b}: {new} pairs, mean AMI (all molecules) {d.round(4).to_dict()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--k", type=float, default=3.5)
    ap.add_argument("--orders", nargs="*", type=int, default=list(range(10)))
    ap.add_argument("--batch-sizes", nargs="*", type=int, required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    q = quality(a.ds, a.k, a.orders, a.batch_sizes, a.force)
    agreement(a.ds, a.k, a.orders, a.batch_sizes, a.force)
    if not q:
        sys.exit("no labels found: run scripts/run/run_batch_size_scan.sh labels first")
    sys.exit(0 if all(r["same_partition"] for r in q) else 1)
