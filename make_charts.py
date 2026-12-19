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


# Who raced. Local rows from every invocation are pooled (same model, same laptop).
SERIES = [
    ("cloud", "qwen/qwen3.8-27b", "Groq · Qwen3.8 27B (cloud)", "#2f8f5b"),
    ("cloud", "nvidia/nemotron-3.5-lightning:free", "OpenRouter · Nemotron 3.5 Lightning (cloud)", CLOUD),
    ("local", "qwen3:8b", "Laptop · Qwen3 8B (local)", LOCAL),
]
SERIES = [x for x in SERIES if not d[(d.side == x[0]) & (d.model == x[1])].empty]


def pick(df, side, model):
    return df[(df.side == side) & (df.model == model)]


# 1. Task 1: TTFT, decode, total, short vs long
s = d[d.task == "sizes"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
w = 0.8 / len(SERIES)
for ax, (col, title, fmt) in zip(axes, [("ttft_s", "Time to first token (s)", "{:.2f}"),
                                        ("decode_tps", "Decode speed (tokens/s)", "{:.0f}"),
                                        ("total_s", "Time to full answer (s)", "{:.2f}")]):
    for i, (side, model, name, color) in enumerate(SERIES):
        g = pick(s, side, model).groupby("size")[col]
        med = [g.median()["short"], g.median()["long"]]
        lo = [med[0] - g.min()["short"], med[1] - g.min()["long"]]
        hi = [g.max()["short"] - med[0], g.max()["long"] - med[1]]
        xs = [p + (i - (len(SERIES) - 1) / 2) * w for p in (0, 1)]
        label_bars(ax, ax.bar(xs, med, w, yerr=[lo, hi], capsize=3, color=color, label=name), fmt)
    ax.set_xticks([0, 1], ["short (~800 tok)", "long (~5,000 tok)"])
    ax.set_title(title)
axes[0].legend(fontsize=9)
fig.suptitle("Task 1: a longer prompt slows the first token, not the decode (median, whiskers = min..max)")
fig.tight_layout()
fig.savefig(OUT / "task1_sizes.png", dpi=140)

# 2. Task 2: warm cache (latest warm run of each model)
w_ = d[d.task == "warm"]
fig, ax = plt.subplots(figsize=(9, 4.8))
for side, model, name, color in SERIES:
    v = pick(w_, side, model)
    if v.empty:
        continue
    v = v[v.invocation == v.invocation.max()].sort_values("run")
    ax.plot(v["run"], v["ttft_s"], marker="o", lw=2, color=color, label=name)
    for r, t in zip(v["run"], v["ttft_s"]):
        ax.annotate(f"{t:.2f}s", (r, t), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=color)
ax.set_yscale("log")
ax.set_xticks(range(5), ["run 0\n(cold)", "run 1", "run 2", "run 3", "run 4"])
ax.set_ylabel("TTFT (s, log scale)")
ax.set_title("Task 2: same 5,000-token prompt sent 5 times")
ax.legend(fontsize=9)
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

# 3b. Task 3 head to head: cloud vs laptop, one at a time and 4 at once
cj = d[(d.task == "job_summary") & (d.side == "cloud")].drop_duplicates(subset=["model", "concurrency"], keep="last")
if not cj.empty:
    rows = []
    for _, r in cj.iterrows():
        name = next((n for sd, m, n, _ in SERIES if sd == "cloud" and m == r.model), r.model)
        rows.append((name, r.concurrency, r.tickets_per_min, next(c for sd, m, _, c in SERIES if m == r.model)))
    for slot, color in SLOT_COLORS.items():
        for _, r in j[j.slots == slot].iterrows():
            if r.concurrency in (1, 4):
                rows.append((f"Laptop · Qwen3 8B, {slot.split(' (')[0]}", r.concurrency, r.tickets_per_min, color))
    rows = pd.DataFrame(rows, columns=["who", "conc", "tpm", "color"]).drop_duplicates(["who", "conc"], keep="last")
    whos = list(dict.fromkeys(rows.who))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.8 / len(whos)
    for i, who in enumerate(whos):
        v = rows[rows.who == who].set_index("conc")
        xs = [k + (i - (len(whos) - 1) / 2) * w for k, c in enumerate((1, 4)) if c in v.index]
        ys = [v.tpm[c] for c in (1, 4) if c in v.index]
        label_bars(ax, ax.bar(xs, ys, w, color=v.color.iloc[0], label=who), "{:.1f}")
    ax.set_xticks([0, 1], ["1 at a time", "4 at once"])
    ax.set_ylabel("tickets per minute")
    ax.set_title("Task 3: 20-ticket job, cloud vs laptop (cloud waits for free-tier rate limits included)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "task3_job_cloud_vs_local.png", dpi=140)
    print(cj[["model", "mode", "concurrency", "wall_s", "tickets_per_min"]].round(1).to_string(index=False))

print("Saved:", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
print(j[["slots", "mode", "concurrency", "wall_s", "tickets_per_min"]].round(1).to_string(index=False))
print(g.round(2).to_string(index=False))
