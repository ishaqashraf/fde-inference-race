# Cloud vs local inference race

**FDE course, Day 2: Inference Engineering exercise** (19 Dec 2026)

The same returns-agent prompt (a policy, a pile of past tickets, one new customer ticket), raced between free cloud models and a model running on my own laptop. Measured, not guessed.

## The contenders

| | ☁️ Cloud (main) | ☁️ Cloud (first attempt) | 💻 Local |
|---|---|---|---|
| **Model** | `qwen/qwen3.8-27b` | `nvidia/nemotron-3.5-lightning:free` | `qwen3:8b` (Q4_K_M) |
| **Size** | Dense **27B** (same Qwen family as local) | MoE, 30B total / 3B active | Dense **8B** |
| **Served by** | **Groq** (LPU chips), free tier | OpenRouter (NVIDIA), free tier | Ollama 0.40 (llama.cpp on Metal) |
| **Hardware** | Groq datacenter | Datacenter GPUs (shared) | MacBook Pro, **Apple M1 Max, 32 GB** |
| **Free-tier limits** | ~100 requests/day, **8,000 tokens/min** | 50 requests/day | None |
| **Network** | Over Wi-Fi (included in TTFT) | Over Wi-Fi (included in TTFT) | None |

Settings everywhere: temperature 0, max 200 output tokens, **thinking off** (so TTFT is the first word the user sees), Ollama context window 32k (no truncation). I started on OpenRouter, ran out of its 50 free requests before Task 3, and re-ran the cloud side on Groq, which also gives a same-family comparison (Qwen 27B vs Qwen 8B).

```mermaid
flowchart LR
    P["Returns-agent prompt<br/>policy + past tickets + new ticket<br/>~800 or ~5,000 tokens"] --> R["race.py<br/>streams every answer<br/>times each token"]
    R -->|OpenAI-compatible API over Wi-Fi| G["☁️ Groq<br/>Qwen3.8 27B"]
    R -->|OpenAI-compatible API over Wi-Fi| O["☁️ OpenRouter<br/>Nemotron 3.5 Lightning"]
    R -->|localhost:11434| L["💻 Ollama on M1 Max<br/>Qwen3 8B"]
    G --> M["TTFT · decode tok/s · total time<br/>prompt / cached tokens"]
    O --> M
    L --> M
    M --> C["results.csv + charts/"]
```

## Results at a glance

| | ☁️ Groq | ☁️ OpenRouter | 💻 Laptop | Winner |
|---|---|---|---|---|
| TTFT, short prompt | **0.13 s** | 0.72 s | 2.24 s | Groq, 17× faster than laptop |
| TTFT, long prompt | **0.49 s** | 1.10 s | 15.94 s | Groq, 33× faster than laptop |
| Decode speed | **~520 tok/s** | ~110 tok/s | ~32–37 tok/s | Groq, ~15× |
| TTFT when the prompt repeats | 0.53 s (no cache effect) | 0.56 s | **0.04 s** | Laptop |
| 20-ticket job, 4 at once | 8.7 tickets/min (rate-limited) | not run (daily cap) | **18.1 tickets/min** (4 slots) | Laptop, on free tiers |

**In one line:** each cloud request is far faster, but on a free tier the rate limit, not the hardware, sets how much work you can push through.

---

## Task 1: short vs long prompt

`python race.py --task sizes --runs 5`. Every prompt starts with a random id, so no cache can help. Local numbers pool 10 runs from two sessions.

![Task 1](charts/task1_sizes.png)

| Measure | Groq, short | Groq, long | OpenRouter, short | OpenRouter, long | Local, short | Local, long |
|---|---|---|---|---|---|---|
| TTFT median (s) | 0.13 | 0.49 | 0.72 | 1.10 | 2.24 | **15.94** |
| TTFT P90 (s) | 0.13 | 0.64 | 0.79 | 1.19 | 2.38 | 16.13 |
| Decode speed median (tok/s) | 520 | 527 | 117 | 109 | 36.6 | 32.1 |
| Time to full answer, median (s) | 0.38 | 0.71 | 1.51 | 1.63 | 4.64 | 18.16 |
| Prompt tokens actually seen | 805 | 5,172 | 803 | 5,130 | 788 | 5,016 (not truncated) |

**Prediction:** TTFT grows, decode speed stays flat. **Confirmed on all three.** Local TTFT grew 7.1× for a 6.4× longer prompt, almost linear, while local decode only dropped from 37 to 32 tok/s. Groq's decode didn't change at all (520 → 527 tok/s).

## Task 2: cold vs warm

`python race.py --task warm --runs 5`. The same 5,000-token prompt sent five times unchanged.

![Task 2](charts/task2_warm.png)

| Measure | Groq | OpenRouter | Local |
|---|---|---|---|
| Warm TTFT, runs 1–4 vs run 0 (s) | 0.53 vs 0.50 (no change) | 0.56 vs 0.78 (−28%) | **0.04 vs 15.03 (−99.7%)** |
| Cached tokens reported | none reported | 4,224 of 5,116 | not reported, but the TTFT drop shows the KV cache was reused |

**Only the laptop and OpenRouter reuse the prompt.** Ollama keeps the last prompt's KV cache, so the 15-second prefill disappears entirely. OpenRouter caches 83% of the prompt but saves only ~0.2 s, because its prefill was already fast. Groq showed no caching on this free tier, and didn't need it: its cold prefill of 5,000 tokens already takes under half a second.

## Task 3: the 20-ticket job

`python race.py --task job --tickets 20 --concurrency 4`

![Task 3 cloud vs local](charts/task3_job_cloud_vs_local.png)

| Measure | Groq (free tier) | Local, 1 slot | Local, 4 slots |
|---|---|---|---|
| 20-ticket job, one at a time (s) | 114.0 | 84.8 | 87.5 |
| 20-ticket job, 4 at once (s) | 137.6 | 83.4 | **66.2** |
| Tickets per minute, 4 at once | 8.7 | 14.4 | **18.1** |
| Median time per ticket once it runs (s) | **0.39** | 4.3 | 12.4 |

**Groq got slower with 4 at once, not faster.** Each Groq ticket takes only 0.39 s of actual work, so in theory 20 tickets need ~8 s. But each ticket is ~900 tokens and the free tier allows 8,000 tokens per minute, which caps it at about **8.9 tickets/min**, almost exactly the 8.7 measured. Sending 4 at once only hit the limit sooner and added retry waits (31 rate-limit pauses across the two Groq job runs).

**The laptop didn't get 4× faster either.** With Ollama's default single request slot, 4 at once took the same time as 1 at a time: the requests just queued. With `OLLAMA_NUM_PARALLEL=4` (a second Ollama server), 4 at once got **26% faster** (83.4 s → 66.2 s), not 4×: each request's decode slowed from ~35 to ~7 tok/s because the four share one GPU. Batching only recovers time the GPU would otherwise leave idle.

## Task 4: push it (concurrency 8 and 16 on local)

`python race.py --task job --only local --concurrency 8` (then 16), with the default single slot and again with `OLLAMA_NUM_PARALLEL=4`.

| Requests in flight | TTFT per ticket, 1 slot | TTFT per ticket, 4 slots | Throughput, 1 slot | Throughput, 4 slots |
|---|---|---|---|---|
| 1 at a time | 2.46 s | 2.36 s | 13.5 tickets/min | 13.7 tickets/min |
| 4 at once | 14.65 s | **2.55 s** | 14.4 tickets/min | **18.1 tickets/min** |
| 8 at once | 31.98 s | 15.83 s | 13.7 tickets/min | 17.7 tickets/min |
| 16 at once | **45.47 s** | not run | 13.3 tickets/min | not run |

![Task 4](charts/task4_concurrency_ttft.png)
![Task 3 and 4 throughput](charts/task3_job_local.png)

**TTFT climbs as soon as requests outnumber the server's slots.** With 1 slot it climbs from 4 at once (14.7 s) to 16 at once (45.5 s) while throughput stays flat at ~14 tickets/min: extra requests only wait in a queue, so each ticket's TTFT becomes its wait plus its own prefill. With 4 slots, 4 at once keeps TTFT at 2.6 s, but at 8 at once it climbs again (15.8 s) because requests 5–8 queue behind the 4 slots. Concurrency beyond your slots (or your rate limit) adds latency, not throughput.

---

## Questions

**1. Going from 800 to 5,000 prompt tokens, which grew: TTFT, decode speed, or both?**
Only TTFT grew (laptop 2.2 s → 15.9 s, Groq 0.13 s → 0.49 s), because prefill has to read every prompt token before the first output token, so it scales with prompt length. Decode generates one token at a time from the cached prompt, so its speed stayed flat (37 → 32 tok/s on the laptop, ~520 tok/s on Groq).

**2. For a live chat agent where users wait on screen, which model would you ship, and what TTFT target would you promise?**
Groq's Qwen 27B: its P90 TTFT was 0.64 s with a 5,000-token context (vs 16 s on the laptop), so I would promise the client **TTFT under 1 s at P90** for prompts up to ~5k tokens, measured from the client's region, on a paid tier, because the free tier's ~100 requests a day and 8,000 tokens a minute can't carry live traffic.

**3. For an overnight batch of 10,000 tickets, which would you ship, and how long would it take?**
On today's free tiers the laptop wins: at its best measured **18.1 tickets/min** it needs 10,000 ÷ 18.1 ≈ **552 min (~9.2 hours)**, which barely fits one night, while free Groq (8.7 tickets/min and ~100 requests a day) would take about 100 days. For the client I would ship Groq on a paid tier sized for the job: 10,000 tickets × ~900 tokens ≈ 9M tokens, so a ~150,000 tokens/min limit finishes in about an hour (each ticket is only 0.39 s of compute).

---

## Traps checked

- **Truncated prompt:** local long prompts showed ~5,016 tokens (Ollama context 32k), so the timings are real. The script warns `TRUNCATED?` if local sees far fewer tokens than the cloud.
- **Hidden thinking:** thinking was off everywhere (`reasoning_effort: none` on Groq, `reasoning.enabled: false` on OpenRouter, `think: false` on Ollama). The script logs `TTFT` (first visible word) and `any` (first token including thinking); they matched on every run.
- **Cold start:** one uncounted warm-up call per side before every task.
- **Accidental cache:** Task 1 and 3 prompts start with a random id; Task 2 removes it on purpose.
- **Rate limits:** the script turns off the SDK's silent retries and restarts the clock on its own retries, so TTFT is always measured on the attempt that succeeded. Job wall-clock times do include the waits, because that's the real throughput.
- **Network:** cloud TTFT includes the round trip over Wi-Fi.
- **Small sample:** 5 runs per cloud cell, 10 per local cell; medians and min–max whiskers shown. The models also differ in size (27B vs 8B), so not every gap is "cloud vs local".

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env               # paste your Groq key (console.groq.com) into CLOUD_API_KEY
ollama pull qwen3:8b
.venv/bin/python race.py --task sizes --runs 5
.venv/bin/python race.py --task warm --runs 5
.venv/bin/python race.py --task job --tickets 20 --concurrency 4
.venv/bin/python make_charts.py    # rebuilds charts/ from results.csv
```

| File | What it is |
|---|---|
| `race.py` | The race: streams every answer, measures TTFT, decode speed, total time and tokens; appends to `results.csv` |
| `make_charts.py` | Builds the charts in `charts/` from `results.csv` |
| `results.csv` | Every measured request from Groq, OpenRouter and the laptop (plus one summary row per job run) |
| `.env.example` | Settings template for Groq (OpenRouter shown as an alternative); the real `.env` with keys is not in the repo |

---

## Hand-in sheet (exercise format)

Models raced: cloud **`qwen/qwen3.8-27b` on Groq (free tier)**, local **`qwen3:8b` on Ollama** on **MacBook Pro, Apple M1 Max GPU (Metal), 32 GB unified memory**.

| Measure | Cloud, short (~800) | Cloud, long (~5k) | Local, short (~800) | Local, long (~5k) |
|---|---|---|---|---|
| TTFT median (s) | 0.13 | 0.49 | 2.24 | 15.94 |
| TTFT P90 (s) | 0.13 | 0.64 | 2.38 | 16.13 |
| Decode speed median (tok/s) | 520 | 527 | 36.6 | 32.1 |
| Time to full answer, median (s) | 0.38 | 0.71 | 4.64 | 18.16 |
| Prompt tokens actually seen | 805 | 5,172 | 788 | 5,016 |

| Measure | Cloud | Local |
|---|---|---|
| Warm TTFT, runs 1–4 vs run 0 (s) | 0.53 vs 0.50 | 0.04 vs 15.03 |
| Cached tokens reported | none reported | not reported by Ollama (TTFT drop shows KV-cache reuse) |
| 20-ticket job, one at a time (s) | 114.0 | 84.8 |
| 20-ticket job, 4 at once (s) | 137.6 | 83.4 (default 1 slot) · 66.2 (`OLLAMA_NUM_PARALLEL=4`) |
| Tickets per minute, 4 at once | 8.7 (free-tier 8,000 tokens/min limit) | 14.4 (1 slot) · 18.1 (4 slots) |

**Task 4 (picked: concurrency 8 and 16 on local):** with 1 slot, TTFT per ticket climbs from 2.5 s (1 at a time) to 14.7 s (4), 32.0 s (8) and 45.5 s (16) while throughput stays at ~14 tickets/min, because requests only queue; with 4 slots TTFT stays at 2.6 s up to 4 at once and climbs again at 8 (15.8 s).

1. **Only TTFT grew** (local 2.2 s → 15.9 s, cloud 0.13 s → 0.49 s), because prefill must process every prompt token before the first output token, while decode produces one token at a time from the cached prompt and stayed flat (~32–37 tok/s local, ~520 tok/s cloud).
2. **Ship the cloud model (Groq) and promise TTFT under 1 s at P90** for prompts up to ~5k tokens (measured P90: 0.64 s, vs 16 s on the laptop), on a paid tier because the free tier's limits can't carry live traffic.
3. **On free tiers the laptop wins:** at 18.1 tickets/min, 10,000 tickets take ≈ 552 min (~9.2 h), versus ~100 days on free Groq (8.7 tickets/min, ~100 requests/day); for a client I'd ship Groq on a paid tier, where ~9M tokens at ~150k tokens/min finishes in about an hour.
