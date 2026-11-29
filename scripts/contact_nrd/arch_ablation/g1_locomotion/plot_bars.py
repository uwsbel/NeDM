"""G1 open-loop error at five times as bars, by family (4 x 3): 1T and 1M (unified loss), 3T, 3M (shrunk tokens), seed 61.

Reads ``horizon_errors.npz`` (in ``artifacts/contact_nrd/arch_ablation/g1_locomotion/``, a stored result of the original runs: NRDLab's ``horizon_eval.py``): one open-loop trace per test
episode from its first state, each episode's errors at every time. One row per family, on its
episodes that reach the family's length (nominal, difficult 10 s; probe_drop 1.2 s;
probe_landing 1.5 s), at five times within it; each bar is the median over the episodes and the
black tick above it the p95. Log axis; every panel's bars start at a third of
its smallest median, so compare bar tops (the values), not bar lengths. Writes ``horizon_bars.png``.

Usage: python scripts/contact_nrd/arch_ablation/g1_locomotion/plot_bars.py
"""
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # layout.py is one folder up
import layout  # noqa: E402

RESULTS = layout.RESULTS / "g1_locomotion"
D = np.load(RESULTS / "horizon_errors.npz")
H = [round(float(h), 2) for h in D["horizons_s"]]
FAMILY = np.where(D["3t_seed61/full"], D["3t_seed61/family"], -1)  # full-length episodes only

BLUE, GREEN, RED, PURPLE = "#1f5fb4", "#12936b", "#d1352b", "#8a3fb0"
MAGENTA = "#d63a8f"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DEG = 180 / math.pi

SERIES = [  # (key, label, colour), the colours of horizon_error.png
    ("3t_seed61", "3T: 3 networks, transformer 4 layers x 4 heads, width 128 (2.53 M)", BLUE),
    ("1t_unified_seed61", "1T: 1 network, transformer 6 layers x 8 heads, width 256 (4.83 M),"
     " unified loss", GREEN),
    ("3m_shrink_seed61", "3M: 3 networks, residual MLP 2 blocks, tokens shrunk before flattening"
     " (2.53 M)", RED),
    ("1m_unified_seed61", "1M: 1 network, residual MLP 2 blocks, width 512, hidden 1986 (4.83 M),"
     " unified loss", PURPLE),
]
PANELS = [  # (metric, title, unit factor, unit)
    ("pos_m", "base position error", 1000.0, "mm"),
    ("angle_rad", "base orientation error", DEG, "deg"),
    ("joint_rms_rad", "joint angle error (RMS)", DEG, "deg"),
]
FAMILIES = [  # (family index, name, length s, times of the bars)
    (0, "nominal", 10, [0.1, 1.0, 2.0, 5.0, 10.0]),
    (1, "difficult", 10, [0.1, 1.0, 2.0, 5.0, 10.0]),
    (2, "probe_drop", 1.2, [0.04, 0.1, 0.2, 0.5, 1.2]),
    (3, "probe_landing", 1.5, [0.04, 0.1, 0.2, 0.5, 1.5]),
]

fig, axes = plt.subplots(len(FAMILIES), len(PANELS), figsize=(17, 17), dpi=150)
width = 0.8 / len(SERIES)
for r, (fam, fam_name, length, TIMES) in enumerate(FAMILIES):
    sel = FAMILY == fam
    cols = [H.index(t) for t in TIMES]
    x = np.arange(len(TIMES))
    for c, (metric, title, factor, unit) in enumerate(PANELS):
        ax = axes[r, c]
        low = min(np.median(factor * D[f"{k}/{metric}"][sel][:, cols], 0).min()
                  for k, *_ in SERIES)
        for i, (key, label, colour) in enumerate(SERIES):
            e = factor * D[f"{key}/{metric}"][sel][:, cols]  # [episodes, times]
            med, p95 = np.median(e, 0), np.quantile(e, 0.95, 0)
            xi = x - 0.4 + width * (i + 0.5)
            ax.bar(xi, med, width * 0.92, color=colour, label=f"{label}: median (bar)")
            ax.scatter(xi, p95, marker="_", s=60, color=INK, linewidths=1.6, zorder=3,
                       label="p95 (tick)" if i == 0 else None)
        ax.set_yscale("log")
        # Bars on a log axis: the same floor (a third of the panel's smallest median) for all.
        ax.set_ylim(bottom=low / 3)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t:g} s" for t in TIMES])
        ax.set_ylabel(f"error ({unit}, log scale)", color=MUTED)
        ax.set_title(f"{fam_name} ({int(sel.sum())} episodes, {length:g} s): {title}", color=INK,
                     loc="left", fontsize=10.5)
        ax.set_xlabel("open-loop time from the episode start", color=MUTED, fontsize=8.5)
        ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.tick_params(which="minor", length=0)
fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, labelcolor=INK,
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("G1 test by family: one open-loop trace per episode from 0 s, to the family's "
             "episode length, seed 61", color=INK, x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 0.99))
out = RESULTS / "horizon_bars.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
for fam, fam_name, length, TIMES in FAMILIES:
    sel = FAMILY == fam
    cols = [H.index(t) for t in TIMES]
    for metric, _, factor, unit in PANELS:
        print(f"{fam_name} {metric} median/p95 ({unit}):")
        for key, *_ in SERIES:
            e = factor * D[f"{key}/{metric}"][sel][:, cols]
            print(f"  {key}: " + "  ".join(f"{t:g}s {m:.2f}/{p:.1f}" for t, m, p in
                                           zip(TIMES, np.median(e, 0), np.quantile(e, 0.95, 0))))
