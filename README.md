# Cloud vs local inference race

**FDE course, Day 2: Inference Engineering exercise** (19 Dec 2026)

The same returns-agent prompt (a policy, a pile of past tickets, one new customer ticket), raced between a free cloud model and a model running on my own laptop. Measured, not guessed.

## The contenders

| | ☁️ Cloud | 💻 Local |
|---|---|---|
| **Model** | `nvidia/nemotron-3.5-lightning:free` | `qwen3:8b` (Q4_K_M) |
| **Size** | Mixture-of-experts, 30B total / **3B active** per token | Dense **8B** |
| **Served by** | OpenRouter (NVIDIA provider), free tier | Ollama 0.40 (llama.cpp on Metal) |
| **Hardware** | Datacenter GPUs (shared) | MacBook Pro, **Apple M1 Max, 32 GB** unified memory |
| **Network** | Over Wi-Fi, so cloud TTFT includes the round trip | None |
| **Cost** | $0 (50 requests/day cap) | $0 per token (my electricity) |

Settings on both sides: temperature 0, max 200 output tokens, **thinking off** (so TTFT is the first word the user sees), context window 32k on Ollama (no truncation).

```mermaid
flowchart LR
    P["Returns-agent prompt<br/>policy + past tickets + new ticket<br/>~800 or ~5,000 tokens"] --> R["race.py<br/>streams every answer<br/>times each token"]
    R -->|OpenAI-compatible API over Wi-Fi| C["☁️ OpenRouter<br/>Nemotron 3.5 Lightning<br/>30B MoE, 3B active"]
    R -->|localhost:11434| L["💻 Ollama on M1 Max<br/>Qwen3 8B"]
    C --> M["TTFT · decode tok/s · total time<br/>prompt / cached tokens"]
    L --> M
    M --> O["results.csv + charts/"]
```

## Results at a glance

| | ☁️ Cloud | 💻 Local | Winner |
|---|---|---|---|
| TTFT, short prompt | **0.72 s** | 2.36 s | Cloud, 3.3× |
| TTFT, long prompt | **1.10 s** | 16.07 s | Cloud, 15× |
| Decode speed | **~110–117 tok/s** | ~32–36 tok/s | Cloud, ~3.3× |
| TTFT when the prompt repeats (warm) | 0.56 s | **0.04 s** | Local, by far |
| 20-ticket batch | not measured: free daily cap hit | 14.4 tickets/min (1 slot) → **18.1** (4 slots) | n/a |

---

## Task 1: short vs long prompt

`python race.py --task sizes --runs 5`. Every prompt starts with a random id, so no cache can help.

![Task 1](charts/task1_sizes.png)

| Measure | Cloud, short (~800) | Cloud, long (~5k) | Local, short (~800) | Local, long (~5k) |
|---|---|---|---|---|
| TTFT median (s) | 0.72 | 1.10 | 2.36 | **16.07** |
| TTFT P90 (s) | 0.79 | 1.19 | 2.39 | 16.29 |
| Decode speed median (tok/s) | 117 | 109 | 36.1 | 32.1 |
| Time to full answer, median (s) | 1.51 | 1.63 | 5.30 | 18.27 |
| Prompt tokens actually seen | 803 | 5,130 | 787 | 5,015 (not truncated) |

**Prediction:** TTFT grows, decode speed stays flat. **Confirmed.** Local TTFT grew 6.8× for a 6.4× longer prompt (almost linear), while local decode only dropped from 36 to 32 tok/s.

## Task 2: cold vs warm

`python race.py --task warm --runs 5`. The same 5,000-token prompt sent five times unchanged.

![Task 2](charts/task2_warm.png)

| Measure | Cloud | Local |
|---|---|---|
| Warm TTFT, runs 1–4 vs run 0 (s) | 0.56 vs 0.78 (−28%) | **0.04 vs 15.81 (−99.7%)** |
| Cached tokens reported | 4,224 of 5,116 | Not reported (Ollama still shows 5,004 prompt tokens), but the TTFT drop shows the KV cache was reused |

**Both sides reuse the prompt.** Locally the effect is dramatic: Ollama keeps the last prompt's KV cache, so prefill is skipped entirely. The cloud caches 83% of the prompt but saves little, because its prefill was already fast and the Wi-Fi round trip dominates what's left.

## Task 3: the 20-ticket job

`python race.py --task job --tickets 20 --concurrency 4`

| Measure | Cloud | Local |
|---|---|---|
| 20-ticket job, one at a time (s) | ~30 *(estimate: 20 × 1.51 s median from Task 1)* | 84.8 |
| 20-ticket job, 4 at once (s) | not measured | 83.4 (1 slot) · **66.2** (4 slots) |
| Tickets per minute, 4 at once | not measured | 14.4 (1 slot) · **18.1** (4 slots) |

**Why the cloud column is missing:** the free OpenRouter tier allows **50 requests per day**. Tasks 1 and 2 plus smoke tests used them up, and the job run got `429 Rate limit exceeded: free-models-per-day`. That is a finding in itself: a free cloud tier can't run even a 40-request batch.

**Local didn't get 4× faster.** With Ollama's default single request slot (`OLLAMA_NUM_PARALLEL` not set), 4 at once took the same time as 1 at a time: the requests just queued. I then started a second Ollama server with `OLLAMA_NUM_PARALLEL=4` and re-ran the job. 4 at once got **26% faster** (83.4 s → 66.2 s), not 4×: each request's decode slowed from ~35 to ~7 tok/s because the four share one GPU. The laptop has one GPU's worth of memory bandwidth; batching only recovers the time it would otherwise leave idle. The cloud provider batches across thousands of users on many GPUs, which is why it should scale close to linearly (not measurable today because of the daily cap).

## Task 4: push it (concurrency 8 and 16 on local)

`python race.py --task job --only local --concurrency 8` (then 16), first with the default single slot, then again with `OLLAMA_NUM_PARALLEL=4`.

| Requests in flight | TTFT per ticket, 1 slot | TTFT per ticket, 4 slots | Throughput, 1 slot | Throughput, 4 slots |
|---|---|---|---|---|
| 1 at a time | 2.46 s | 2.36 s | 13.5 tickets/min | 13.7 tickets/min |
| 4 at once | 14.65 s | **2.55 s** | 14.4 tickets/min | **18.1 tickets/min** |
| 8 at once | 31.98 s | 15.83 s | 13.7 tickets/min | 17.7 tickets/min |
| 16 at once | **45.47 s** | not run | 13.3 tickets/min | not run |

![Task 4](charts/task4_concurrency_ttft.png)
![Task 3 and 4 throughput](charts/task3_job_local.png)

**TTFT climbs as soon as requests outnumber the server's slots.** With 1 slot it climbs from 4 at once (14.7 s) to 16 at once (45.5 s) while throughput stays flat at ~14 tickets/min: extra requests only wait in a queue, so each ticket's TTFT becomes its wait plus its own prefill. With 4 slots, 4 at once keeps TTFT at 2.6 s, but at 8 at once it climbs again (15.8 s) because requests 5–8 queue behind the 4 slots. Concurrency beyond your slots adds latency, not throughput. In production you'd use a server built for batching (vLLM with continuous batching on NVIDIA GPUs) and cap in-flight requests at what keeps TTFT inside the target.

---

## Questions

**1. Going from 800 to 5,000 prompt tokens, which grew: TTFT, decode speed, or both?**
Only TTFT grew (local 2.4 s → 16.1 s, cloud 0.7 s → 1.1 s), because prefill has to read every prompt token before the first output token, so it scales with prompt length. Decode generates one token at a time from the cached prompt, so its speed stayed flat (36 → 32 tok/s locally, ~110 tok/s in the cloud).

**2. For a live chat agent where users wait on screen, which model would you ship, and what TTFT target would you promise?**
The cloud model: its P90 TTFT was 1.19 s even with a 5,000-token context (vs 16 s on the laptop), so I would promise the client **TTFT under 1.5 s at P90** for prompts up to ~5k tokens, measured from the client's region, on a paid tier (the free tier's 50 requests/day and shared queue can't carry live traffic).

**3. For an overnight batch of 10,000 tickets, which would you ship, and how long would it take?**
Even tuned with 4 parallel slots, the laptop's best measured rate is **18.1 tickets/min**, so 10,000 ÷ 18.1 ≈ **552 min (~9.2 hours)**: it barely fits one night, with no margin for retries and the laptop tied up. So I would ship the cloud model on a paid tier: at the ~40 tickets/min one-at-a-time rate estimated from Task 1 that is ~4 hours, and with parallel requests well under an hour, for a few cents of tokens (the free tier's 50 requests/day would take 200 days).

---

## Traps checked

- **Truncated prompt:** local long prompts showed 5,015 tokens (Ollama context 32k), so the timings are real. The script warns `TRUNCATED?` if local sees far fewer tokens than the cloud.
- **Hidden thinking:** thinking was off on both sides. The script logs both `TTFT` (first visible word) and `any` (first token including thinking); they matched.
- **Cold start:** one uncounted warm-up call per side before every task.
- **Accidental cache:** Task 1 and 3 prompts start with a random id; Task 2 removes it on purpose.
- **Network:** cloud TTFT includes the round trip over Wi-Fi.
- **Small sample:** 5 runs per cell; medians and min–max whiskers shown. The two models also differ in family and size, so not every gap is "cloud vs local".

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env               # paste your OpenRouter key into CLOUD_API_KEY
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
| `results.csv` | Every measured request (plus one summary row per job run) |
| `.env.example` | Settings template; the real `.env` with the key is not in the repo |
