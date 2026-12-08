"""Batch-size scan of the two batched implementations on one library (ChEMBL34), k = 3.5.

  batch_size_quality_chembl34    clusters, singletons, within-cluster iSIM, scaffold purity and AMI with Murcko
                                 scaffolds and ChEMBL targets against the batch size
  batch_size_agreement_chembl34  AMI with bblean serial on a different input order against the batch size (all
                                 molecules, 20 and 50 largest clusters), next to the floor (bblean serial against itself)

Points: mean and 95 % interval over input orders (pairs of orders for the agreement), joined along the batch size.
bblean batched and nvMolKit batched give the same clusters at every batch size (`same_partition` in the table), so
their points coincide (ring under dot). bblean serial has no batch size: its mean is a horizontal line, its 95 %
interval a band.
Data: data/batch_size/quality.csv, agreement.csv (scripts/metrics/batch_size_scan.py); bblean serial from
data/quality/by_run and data/quality/agreement.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import common as C  # noqa: E402

DS, K = "chembl34", 3.5
PANELS = [("clusters", "Clusters (thousands)", 1e-3), ("singleton_fraction", "Singletons (% of molecules)", 100),
          ("isim", "Within-cluster iSIM ↑", 1), ("scaffold_purity", "Scaffold purity ↑", 1),
          ("scaf_ami", "AMI, scaffolds ↑", 1), ("tgt_ami", "AMI, targets ↑", 1)]
SUBSETS = [("all", "All molecules"), ("top20", "20 largest clusters"), ("top50", "50 largest clusters")]
BATCHED = ["bblean_batched", "nvmolkit_batched"]
TICKS = (1, 16, 256, 4096, 65536)


def batch_axis(ax):
    ax.set_xscale("log", base=2)
    C.plain_log(ax, axis="x", ticks=TICKS)
    ax.set_xlabel("batch size")
    ax.grid(axis="x", visible=False)


def series(ax, groups):
    """groups: {batch size: values}. Mean and 95 % interval per batch size, both batched implementations."""
    xs = sorted(groups)
    stats = [C.mean_ci(groups[x]) for x in xs]
    for p in BATCHED:
        C.errbar(ax, xs, [s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats], p, lw=0.9)


def reference(ax, values):
    """bblean serial: mean line and 95 % band across the panel."""
    m, lo, hi = C.mean_ci(values)
    ax.axhspan(lo, hi, color=C.BB_SER, alpha=0.18, lw=0, zorder=0)
    ax.axhline(m, color=C.BB_SER, lw=1.2, zorder=1)


def handles(serial_label):
    hs = [Line2D([], [], color=C.QP[p]["color"], marker="o", lw=0.9, label=C.QP[p]["label"], **C.overlay(p))
          for p in BATCHED]
    return hs + [Line2D([], [], color=C.BB_SER, lw=1.2, label=serial_label)]


def quality():
    f = C.P.BATCH_SIZE / "quality.csv"
    if not f.exists():
        C.waiting(f"batch_size_quality_{DS}", "data/batch_size/quality.csv"); return
    d = pd.read_csv(f)
    d = d[(d.dataset == DS) & (d.k == K)]
    ser = C.load_metrics(DS)
    ser = ser[(ser.implementation == "bblean_serial") & (ser.k == K) & ser.seed.isin(d.seed.unique())]
    fig, axs = plt.subplots(2, 3, figsize=(C.FULLW, 3.7))
    for ax, (col, title, sc) in zip(axs.ravel(), PANELS):
        series(ax, {b: g[col] * sc for b, g in d.groupby("batch_size")})
        if len(ser):
            reference(ax, ser[col] * sc)
        batch_axis(ax); ax.set_title(title, fontsize=7)
    for ax in axs[0]:
        ax.set_xlabel("")
    C.title(fig, f"{C.DS_NAME[DS]}, k = {K:g}, {d.seed.nunique()} input orders", y=0.96)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98), w_pad=1.0)
    fig.legend(handles=handles("bblean serial"), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    C.save(fig, f"batch_size_quality_{DS}")


def agreement():
    f = C.P.BATCH_SIZE / "agreement.csv"
    if not f.exists():
        C.waiting(f"batch_size_agreement_{DS}", "data/batch_size/agreement.csv"); return
    d = pd.read_csv(f)
    d = d[(d.dataset == DS) & (d.k == K) & (d["pair"] == "serial_vs_batched")]
    g = C.P.QUALITY / "agreement.csv"
    floor = pd.read_csv(g) if g.exists() else pd.DataFrame()
    if len(floor):
        floor = floor[(floor.dataset == DS) & (floor.k == K) & (floor.implementation_a == "bblean_serial")
                      & (floor.implementation_b == "bblean_serial")]
    fig, axs = plt.subplots(1, 3, figsize=(C.FULLW, 2.3))
    for ax, (sub, title) in zip(axs, SUBSETS):
        series(ax, {b: v.ami for b, v in d[d.subset == sub].groupby("batch_size")})
        if len(floor):
            reference(ax, floor[floor.subset == sub].ami)
        batch_axis(ax); ax.set_title(title, fontsize=7)
    axs[0].set_ylabel("AMI with bblean serial ↑")
    C.title(fig, f"{C.DS_NAME[DS]}, k = {K:g}, runs on different input orders", y=0.94)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97), w_pad=1.0)
    fig.legend(handles=handles("bblean serial against itself (floor)"), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    C.save(fig, f"batch_size_agreement_{DS}")


if __name__ == "__main__":
    C.style()
    quality()
    agreement()
