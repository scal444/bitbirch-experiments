"""Time and peak memory of the two batched implementations against the batch size, one library (ChEMBL34), k = 3.5.

  batch_size_time_chembl34    wall time against batch size: nvMolKit batched (GPU), bblean batched (36 threads);
                              bblean serial (one thread, no batch size) as a horizontal line
  batch_size_memory_chembl34  peak memory against batch size: GPU pool plus the device copy of the input for nvMolKit,
                              host peak for bblean batched

Only measured runs are drawn. Data: data/batch_size/timings.csv (scripts/run/run_batch_size_scan.sh timing); bblean
serial from data/timing/timings.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import common as C  # noqa: E402

DS = "chembl34"
TICKS = (1, 16, 256, 4096, 65536)


def load():
    f = C.P.BATCH_SIZE / "timings.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    d = d[(d.set == DS) & (d.k == 3.5) & (d.bf == C.P.BF)].sort_values("when")
    d = d.drop_duplicates(["implementation", "batch_size", "threads"], keep="last")  # the latest run per setting
    gpu = d.implementation == "nvmolkit_batched"
    d["peak_gib"] = (d.gpu_pool_peak_gib + d.gpu_input_gib).where(gpu, d.host_peak_gib)
    return d.sort_values("batch_size")


def panel(ax, d, col):
    items = []
    for p in ("bblean_batched", "nvmolkit_batched"):
        g = d[d.implementation == p]
        if g.empty:
            continue
        st = C.PP[p]
        name = st["label"] if p == "nvmolkit_batched" else f"{st['label']} ({int(g.threads.iloc[0])} threads)"
        ax.plot(g.batch_size, g[col], color=st["color"], marker="o", ms=3)
        items.append((g.batch_size.iloc[-1], g[col].iloc[-1], name, st["color"]))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("batch size")
    return items


def main():
    C.style()
    d = load()
    if d.empty:
        C.waiting(f"batch_size_time_{DS}", "data/batch_size/timings.csv"); return
    fig, ax = plt.subplots(figsize=(C.COLW + 1.2, 2.6))
    items = panel(ax, d, "seconds_min")
    ser = C.load_perf()
    ser = ser[(ser.implementation == "bblean_serial") & (ser.dataset == DS)] if len(ser) else ser
    if len(ser):
        v = ser.seconds.min()
        ax.plot([d.batch_size.min(), d.batch_size.max()], [v, v], color=C.BB_SER, lw=1.2)
        items.append((d.batch_size.max(), v, "bblean serial (1 thread)", C.BB_SER))
    C.plain_log(ax, axis="x", ticks=TICKS); C.plain_log(ax)
    ax.set_ylabel("seconds"); ax.set_title(f"Wall time, {C.PERF_DS[DS]}")
    C.end_labels(ax, items)
    fig.tight_layout()
    C.save(fig, f"batch_size_time_{DS}")

    fig, ax = plt.subplots(figsize=(C.COLW + 1.2, 2.6))
    items = panel(ax, d, "peak_gib")
    ax.set_ylim(1, 50)
    C.plain_log(ax, axis="x", ticks=TICKS); C.plain_log(ax)
    ax.set_ylabel("peak memory (GiB)"); ax.set_title(f"Peak memory, {C.PERF_DS[DS]}")
    C.end_labels(ax, items)
    fig.tight_layout()
    C.save(fig, f"batch_size_memory_{DS}")


if __name__ == "__main__":
    main()
