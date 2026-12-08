"""Speed figures: time against size and time against workers for the four implementations.

  (a) time_vs_size_zinc20: time against size, ZINC20 subsets 10M-101M (log-log; bblean serial on 1
      thread, bblean split-merge and bblean batched at 36 processes / threads, nvMolKit batched on the GPU), direct
      labels with the time at the largest size and nvMolKit's speed-up over bblean serial there;
  (b) time_vs_workers_enamine10m: time against workers on Enamine 10M, linear axes beside log-log axes:
      bblean batched against threads, bblean split-merge (parts = processes = P) against processes, bblean serial
      as one point at 1, nvMolKit as a dashed line. The same pair for ChEMBL34: time_vs_workers_chembl34
  Peak memory against size (host peak RSS for CPU implementations, GPU pool + input for nvMolKit):
      memory_zinc20
k = 3.5, bf 1024. Only measured runs are drawn. Data: data/timing/timings.csv (scripts/run/run_timings.sh).
Output: plots/timing/ of the results folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

SIZE_IMPLS = ["bblean_serial", "bblean_split_merge", "bblean_batched", "nvmolkit_batched"]
MAIN_SWEEP = "ena10m"  # the ChEMBL34 sweep is a secondary figure
SI_SWEEP = "chembl34"


def threshold(s):
    from scripts.run import perf
    return perf.SETS[perf.base_of(s)][2]


def size_panel(ax, m, col, unit):
    items = []
    last = {}
    for p in SIZE_IMPLS:
        g = m[m.implementation == p].dropna(subset=[col]).sort_values("n")
        if g.empty:
            continue
        st = C.PP[p]
        ax.plot(g.n / 1e6, g[col], color=st["color"], marker="o", ms=3, ls=C.LS.get(p, "-"))
        x, y = g.n.iloc[-1] / 1e6, g[col].iloc[-1]
        last[p] = (x, y)
        val = C.fmt_s(y) if unit == "s" else f"{y:,.0f} GiB" if y >= 10 else f"{y:.1f} GiB"
        items.append((x, y, f"{st['label']}  {val}", st["color"]))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(8, 125)
    ax.set_xticks([10, 25, 50, 101.27], ["10", "25", "50", "101"]); ax.minorticks_off()
    ax.set_xlabel("molecules (millions)")
    return items, last


def workers_panel(ax, perf, ds, loglog=False):
    sweep = lambda p: perf[(perf.implementation == p) & (perf.dataset == ds)].dropna(subset=["threads"])  # noqa: E731
    g_b = sweep("bblean_batched").sort_values("threads")
    g_m = sweep("bblean_split_merge").sort_values("threads")
    ser = perf[(perf.implementation == "bblean_serial") & (perf.dataset == ds)]
    gpu = perf[(perf.implementation == "nvmolkit_batched") & (perf.dataset == ds)]
    items = []
    for g, p in ((g_m, "bblean_split_merge"), (g_b, "bblean_batched")):
        if len(g):
            st = C.PP[p]
            ax.plot(g.threads, g.seconds, color=st["color"], marker="o", ms=3, ls=C.LS.get(p, "-"))
            items.append((g.threads.iloc[-1], g.seconds.iloc[-1], f"{st['label']}  {C.fmt_s(g.seconds.iloc[-1])}",
                          st["color"]))
    if len(gpu):
        v = gpu.seconds.min()
        ax.plot([1, 72], [v, v], color=C.NV, lw=1.2)  # solid: dashed is split-merge
        items.append((72, v, f"{C.PP['nvmolkit_batched']['label']}  {C.fmt_s(v)}", C.NV))
    if len(ser):
        v = ser.seconds.min()
        ax.plot([1], [v], marker="o", color=C.BB_SER, ls="none", ms=5, mec=C.SURFACE, mew=0.8, zorder=4)
        ax.annotate(f"{C.PP['bblean_serial']['label']}  {C.fmt_s(v)}", (1, v), xytext=(12, 12),
                    textcoords="offset points",
                    color=C.BB_SER, fontsize=6.5, fontweight="bold", va="center",
                    arrowprops=dict(arrowstyle="-", color=C.BB_SER, lw=0.6, shrinkA=0, shrinkB=3))
    ax.set_xlabel("CPU threads / processes")
    if loglog:
        ax.set_xscale("log"); ax.set_xlim(0.8, 90)
        C.plain_log(ax, axis="x", ticks=(1, 2, 4, 8, 16, 36, 72))
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        lo = max(t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if t <= lo)  # start at a tick below the lowest line
        ax.set_ylim(lo, hi * 2.2)
        C.plain_log(ax)
        ax.set_title(f"{C.PERF_DS[ds]}, log-log axes")
    else:
        ax.set_xlim(-1, 75)
        ax.set_xticks([1, 16, 36, 72])
        ax.set_ylim(0, None)
        ax.set_title(f"{C.PERF_DS[ds]}, linear axes")
    return items


def main():
    C.style()
    perf = C.load_perf()
    zinc = perf[perf.dataset.astype(str).str.startswith("zinc")] if len(perf) else perf
    if zinc.empty:
        C.waiting("time_vs_size_zinc20", "ZINC20 timings in data/timing/timings.csv"); return
    m = C.main_setting(zinc.dropna(subset=["n"]))
    fig, ax = plt.subplots(figsize=(C.COLW, 2.6))  # time against size
    items, last = size_panel(ax, m, "seconds", "s")
    ax.set_ylim(1, 5000); C.plain_log(ax)
    ax.set_ylabel("seconds"); ax.set_title("Wall time, ZINC20 subsets")
    C.end_labels(ax, items, fontsize=6)
    fig.tight_layout()
    C.save(fig, "time_vs_size_zinc20")

    for ds, name in ((MAIN_SWEEP, "time_vs_workers_enamine10m"),  # time against threads / processes
                     (SI_SWEEP, "time_vs_workers_chembl34")):
        fig, axs = plt.subplots(1, 2, figsize=(C.FULLW, 2.6))
        for ax, loglog in zip(axs, (False, True)):
            C.end_labels(ax, workers_panel(ax, perf, ds, loglog=loglog), floor=5)
        axs[0].set_ylabel("seconds")
        fig.tight_layout(w_pad=1.5)
        C.save(fig, name)

    fig, ax = plt.subplots(figsize=(C.COLW, 2.6))  # memory against size
    mm = m.copy()  # nvMolKit: GPU pool peak plus the device copy of the input, as host peak RSS includes it for the CPU
    g = mm.implementation == "nvmolkit_batched"
    mm.loc[g, "peak_gib"] = mm.loc[g, "peak_gib"] + mm.loc[g, "gpu_input_gib"]
    items, _ = size_panel(ax, mm, "peak_gib", "GiB")
    ax.set_ylim(2, 50); C.plain_log(ax)
    ax.set_ylabel("peak memory (GiB)"); ax.set_title("Peak memory, ZINC20 subsets")
    C.end_labels(ax, items)
    fig.tight_layout()
    C.save(fig, "memory_zinc20")


if __name__ == "__main__":
    main()
