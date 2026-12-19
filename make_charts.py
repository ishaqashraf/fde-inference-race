#!/usr/bin/env python3
"""Turns results.csv into the README charts in charts/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)
CLOUD, LOCAL = "#3b6ea8", "#d9822b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

d = pd.read_csv(HERE / "results.csv")
d = d[d.error.isna()]


def label_bars(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")


# 1. Task 1: TTFT, decode, total, short vs long
s = d[d.task == "sizes"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (col, title, fmt) in zip(axes, [("ttft_s", "Time to first token (s)", "{:.2f}"),
                                        ("decode_tps", "Decode speed (tokens/s)", "{:.0f}"),
                                        ("total_s", "Time to full answer (s)", "{:.2f}")]):
    x, w = [0, 1], 0.36
    for i, (side, color) in enumerate([("cloud", CLOUD), ("local", LOCAL)]):
        g = s[s.side == side].groupby("size")[col]
        med = [g.median()["short"], g.median()["long"]]
        lo = [med[0] - g.min()["short"], med[1] - g.min()["long"]]
        hi = [g.max()["short"] - med[0], g.max()["long"] - med[1]]
        bars = ax.bar([p + (i - 0.5) * w for p in x], med, w, yerr=[lo, hi], capsize=4, color=color, label=side)
        label_bars(ax, bars, fmt)
    ax.set_xticks(x, ["short (~800 tok)", "long (~5,000 tok)"])
    ax.set_title(title)
axes[0].legend()
fig.suptitle("Task 1: a longer prompt slows the first token, not the decode (median, whiskers = min..max, 5 runs)")
fig.tight_layout()
fig.savefig(OUT / "task1_sizes.png", dpi=140)

# 2. Task 2: warm cache
w_ = d[d.task == "warm"]
fig, ax = plt.subplots(figsize=(8, 4.4))
for side, color in [("cloud", CLOUD), ("local", LOCAL)]:
    v = w_[w_.side == side].sort_values("run")
    ax.plot(v["run"], v["ttft_s"], marker="o", lw=2, color=color, label=side)
    for r, t in zip(v["run"], v["ttft_s"]):
        ax.annotate(f"{t:.2f}s", (r, t), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=color)
ax.set_yscale("log")
ax.set_xticks(range(5), ["run 0\n(cold)", "run 1", "run 2", "run 3", "run 4"])
ax.set_ylabel("TTFT (s, log scale)")
ax.set_title("Task 2: same 5,000-token prompt sent 5 times")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "task2_warm.png", dpi=140)

# 3. Task 3 + 4: local job, Ollama with 1 request slot vs 4 parallel slots.
# Runs from 13:56 on 19 Dec used a second Ollama server started with OLLAMA_NUM_PARALLEL=4.
PARALLEL_FROM = "2026-12-19T13:56"
loc = d[d.side == "local"].copy()
loc["slots"] = loc.timestamp.ge(PARALLEL_FROM).map({True: "4 slots (OLLAMA_NUM_PARALLEL=4)", False: "1 slot (default)"})
SLOT_COLORS = {"1 slot (default)": "#c9c9c9", "4 slots (OLLAMA_NUM_PARALLEL=4)": LOCAL}

j = loc[loc.task == "job_summary"].drop_duplicates(subset=["slots", "concurrency"], keep="last")
jr = loc[loc.task == "job"]
g = jr.groupby(["slots", "concurrency"]).agg(ttft=("ttft_s", "median"), total=("total_s", "median")).reset_index()


def grouped(ax, df, col, fmt):
    concs = sorted(df.concurrency.unique())
    w = 0.38
    for i, (slot, color) in enumerate(SLOT_COLORS.items()):
        v = df[df.slots == slot].set_index("concurrency")[col]
        xs = [k + (i - 0.5) * w for k in range(len(concs)) if c_in(v, concs[k])]
        ys = [v[c] for c in concs if c in v.index]
        label_bars(ax, ax.bar(xs, ys, w, color=color, label=slot), fmt)
    ax.set_xticks(range(len(concs)), ["1 at a time" if c == 1 else f"{c} at once" for c in concs])
    ax.legend(fontsize=9)


def c_in(v, c):
    return c in v.index


fig, ax = plt.subplots(figsize=(9, 4.6))
grouped(ax, j, "tickets_per_min", "{:.1f}")
ax.set_ylabel("tickets per minute")
ax.set_title("Tasks 3 and 4: 20-ticket job on the laptop (qwen3:8b)")
fig.tight_layout()
fig.savefig(OUT / "task3_job_local.png", dpi=140)

fig, ax = plt.subplots(figsize=(9, 4.6))
grouped(ax, g, "ttft", "{:.2f}")
ax.set_ylabel("median TTFT per ticket (s)")
ax.set_title("Task 4: TTFT as more requests are in flight")
fig.tight_layout()
fig.savefig(OUT / "task4_concurrency_ttft.png", dpi=140)

print("Saved:", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
print(j[["slots", "mode", "concurrency", "wall_s", "tickets_per_min"]].round(1).to_string(index=False))
print(g.round(2).to_string(index=False))
