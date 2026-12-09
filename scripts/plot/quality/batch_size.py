"""Batch-size scan of the two batched implementations on one library (ChEMBL34), k = 3.5.

  batch_size_chembl34   three panels on one batch-size axis: within-cluster iSIM, scaffold purity, wall time

iSIM and scaffold purity: mean and 95 % interval over input orders, from the nvMolKit batched labels. bblean batched
gives the same clusters at every batch size and input order (`same_partition` in the table), so it has no series of
its own there. bblean serial has no batch size: its mean is a horizontal line, its 95 % interval a band.
Wall time: input order 0, nvMolKit batched (GPU) and bblean batched (CPU threads), mean and 95 % interval over the
timed repeats. Only measured runs are drawn.
Data: data/batch_size/quality.csv (scripts/metrics/batch_size_scan.py), data/batch_size/timings.csv
(scripts/run/run_batch_size_scan.sh timing); bblean serial from data/quality/by_run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import common as C  # noqa: E402

DS, K = "chembl34", 3.5
QUALITY = [("isim", "Within-cluster iSIM ↑"), ("scaffold_purity", "Scaffold purity ↑")]
BATCHED = ["bblean_batched", "nvmolkit_batched"]
TICKS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)


def load_time():
    f = C.P.BATCH_SIZE / "timings.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    d = d[(d.set == DS) & (d.k == K) & (d.bf == C.P.BF)].sort_values("when")
    d = d.drop_duplicates(["implementation", "batch_size", "threads"], keep="last")  # the latest run per setting
    return d.sort_values("batch_size")


def main():
    C.style()
    name = f"batch_size_{DS}"
    f = C.P.BATCH_SIZE / "quality.csv"
    t = load_time()
    if not f.exists() or t.empty:
        C.waiting(name, "data/batch_size/quality.csv, timings.csv"); return
    d = pd.read_csv(f)
    d = d[(d.dataset == DS) & (d.k == K)]
    ser = C.load_metrics(DS)
    ser = ser[(ser.implementation == "bblean_serial") & (ser.k == K) & ser.seed.isin(d.seed.unique())]

    fig, axs = plt.subplots(3, 1, figsize=(C.COLW + 1.0, 5.0), sharex=True)
    for ax, (col, label) in zip(axs, QUALITY):
        groups = {b: g[col] for b, g in d.groupby("batch_size")}
        xs = sorted(groups)
        stats = [C.mean_ci(groups[x]) for x in xs]
        ax.errorbar(xs, [s[0] for s in stats], yerr=[[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]],
                    color=C.NV, marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.8)
        if len(ser):
            m, lo, hi = C.mean_ci(ser[col])
            ax.axhspan(lo, hi, color=C.BB_SER, alpha=0.18, lw=0, zorder=0)
            ax.axhline(m, color=C.BB_SER, lw=1.2, zorder=1)
        ax.set_ylabel(label)

    ax = axs[2]
    threads = None
    for p in BATCHED:
        g = t[t.implementation == p]
        if g.empty:
            continue
        if p == "bblean_batched":
            threads = int(g.threads.iloc[0])
        stats = [C.mean_ci([float(v) for v in str(r).split()]) for r in g.seconds_all]
        ax.errorbar(g.batch_size, [s[0] for s in stats],
                    yerr=[[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]],
                    color=C.QP[p]["color"], marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.8)
    ax.set_yscale("log")
    C.plain_log(ax)
    ax.set_ylabel("Wall time (s) ↓")
    ax.set_xscale("log", base=2)
    C.plain_log(ax, axis="x", ticks=TICKS)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_xlabel("batch size")
    for a in axs:
        a.grid(axis="x", visible=False)

    cpu = C.QP["bblean_batched"]["label"] + (f" ({threads} threads)" if threads else "")
    hs = [Line2D([], [], color=C.NV, marker="o", ms=3, lw=1.2, label=C.QP["nvmolkit_batched"]["label"]),
          Line2D([], [], color=C.OURS, marker="o", ms=3, lw=1.2, label=cpu),
          Line2D([], [], color=C.BB_SER, lw=1.2, label="bblean serial")]
    C.title(fig, f"Batch size, {C.DS_NAME[DS]}, k = {K:g}", y=0.975)
    fig.tight_layout(rect=(0, 0.035, 1, 0.99), h_pad=0.6)
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    C.save(fig, name)


if __name__ == "__main__":
    main()
