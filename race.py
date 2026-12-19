#!/usr/bin/env python3
"""Cloud vs local inference race.

Sends the same returns-agent prompt to a cloud model (OpenAI-compatible API, e.g. OpenRouter)
and to a local model (Ollama), and measures:

  TTFT        time to the first word the user sees (thinking tokens excluded)
  TTFT_any    time to the first token of any kind (thinking included)
  decode      output tokens per second after the first token
  total       time to the full answer
  prompt/out  token counts as reported by each server, plus cached prompt tokens

Tasks
  --task sizes   short (~800) vs long (~5k) prompt, every prompt unique (no cache)
  --task warm    the same long prompt N times (cache allowed on purpose)
  --task job     N short tickets one at a time, then --concurrency at once

Results are appended to results.csv and plotted to race.png (bars = median, whiskers = min..max).
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

# ---------------------------------------------------------------- config (.env)
CLOUD_BASE_URL = os.getenv("CLOUD_BASE_URL", "https://openrouter.ai/api/v1")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "nvidia/nemotron-3.5-lightning:free")
CLOUD_REASONING_EFFORT = os.getenv("CLOUD_REASONING_EFFORT", "none").strip().lower()
CLOUD_PRICE_IN = float(os.getenv("CLOUD_PRICE_IN") or 0)    # USD per 1M input tokens
CLOUD_PRICE_OUT = float(os.getenv("CLOUD_PRICE_OUT") or 0)  # USD per 1M output tokens
CLOUD_MAX_RETRIES = int(os.getenv("CLOUD_MAX_RETRIES") or 4)  # free models return 429 when busy

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "qwen3:8b")
LOCAL_REASONING_EFFORT = os.getenv("LOCAL_REASONING_EFFORT", "none").strip().lower()

MAX_TOKENS = int(os.getenv("MAX_TOKENS") or 200)
SIZE_TARGETS = {"short": 900, "long": 5000}   # build targets; measured ~800 and ~5,000 real tokens
CHARS_PER_TOKEN = 3.1                          # measured: Qwen 3 and Nemotron average ~3.1 chars/token here

RESULTS_CSV = HERE / "results.csv"
PLOT_PNG = HERE / "race.png"

COLUMNS = [
    "timestamp", "invocation", "task", "side", "model", "size", "run", "mode", "concurrency",
    "ttft_s", "ttft_any_s", "decode_tps", "total_s",
    "prompt_tokens", "completion_tokens", "cached_tokens", "est_prompt_tokens",
    "cost_usd", "wall_s", "tickets_per_min", "warning", "error",
]

# ---------------------------------------------------------------- the prompt
POLICY = """You are the returns agent for Northwind Home, an online store selling kitchenware, bedding and small electronics.
Follow this returns policy exactly.

1. Window. Unused items can be returned within 30 days of delivery for a full refund to the original payment method. Days 31 to 60: store credit only. After 60 days: no return, but for electronics give the manufacturer warranty contact.
2. Condition. Items must be unused and in original packaging. Opened bedding and pillows cannot be returned for hygiene reasons unless faulty.
3. Faulty or damaged on arrival. If the customer reports damage within 7 days of delivery with a photo, refund in full or send a replacement (customer's choice). No return is needed for items under USD 40. Items of USD 40 or more must be sent back with a prepaid label.
4. Wrong item sent. Send the correct item at no cost and a prepaid label for the wrong one. Refund the shipping if the customer paid for express delivery.
5. Shipping costs. Original shipping is refunded only for faulty, damaged or wrong items. Return shipping for change-of-mind returns is USD 6.95, deducted from the refund.
6. Final sale. Items marked Final Sale (clearance) cannot be returned unless faulty.
7. Escalation. Escalate to a human supervisor if the refund is over USD 500, if the customer mentions a chargeback, legal action or injury, or if the same customer has had 3 or more returns in the last 90 days.
8. Tone. Be warm and brief. Never promise anything the policy does not allow. Never ask for card numbers.

Answer format:
Line 1: DECISION: one of REFUND, STORE_CREDIT, REPLACEMENT, REJECT, ESCALATE.
Then a reply to the customer of at most 120 words."""

PRODUCTS = [
    ("cast-iron skillet 28cm", 49), ("bamboo cutting board set", 24), ("linen duvet cover, queen", 119),
    ("memory foam pillow", 39), ("espresso machine Barista Pro", 389), ("stand mixer 5L", 279),
    ("electric kettle 1.7L", 35), ("chef's knife 20cm", 89), ("cotton sheet set, king", 74),
    ("air fryer 6L", 129), ("ceramic dinner plates x6", 58), ("robot vacuum S7", 549),
    ("weighted blanket 7kg", 99), ("glass food containers x10", 32), ("smart LED desk lamp", 45),
]
FIRST = ["Ayesha", "Bilal", "Sara", "Omar", "Hina", "Daniel", "Maria", "Kenji", "Fatima", "Lucas",
         "Zara", "Ahmed", "Priya", "Tom", "Leila", "Noah", "Sana", "Yusuf", "Emma", "Raza"]
LAST = ["Khan", "Malik", "Ahmed", "Smith", "Garcia", "Tanaka", "Iqbal", "Silva", "Chen", "Hussain"]


def _history_ticket(rng: random.Random, n: int) -> str:
    """One past ticket whose resolution follows the policy, so the context is consistent."""
    product, price = rng.choice(PRODUCTS)
    days = rng.randint(1, 80)
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    kind = rng.choice(["mind", "mind", "damaged", "wrong", "late", "final", "bedding", "escalate"])
    if kind == "mind":
        msg = f"I changed my mind about the {product}. It is unused and still boxed. It arrived {days} days ago."
        if days <= 30:
            res = f"REFUND USD {price - 6.95:.2f} (USD {price} minus USD 6.95 return shipping). Prepaid label sent."
        elif days <= 60:
            res = f"STORE_CREDIT USD {price:.2f}, day {days} is inside the 31-60 day window."
        else:
            res = f"REJECT, day {days} is past 60 days."
    elif kind == "damaged":
        d = rng.randint(1, 10)
        msg = f"The {product} arrived broken {d} days ago. Photo attached."
        if d > 7:
            res = "REJECT damage claim, reported after 7 days; offered standard return window instead."
        elif price < 40:
            res = "REPLACEMENT sent, no return needed (under USD 40)."
        else:
            res = "REFUND in full on receipt of item; prepaid label sent (USD 40 or more)."
    elif kind == "wrong":
        msg = f"You sent me the wrong item. I ordered the {product} and paid for express delivery."
        res = "REPLACEMENT of correct item at no cost, prepaid label for wrong item, express shipping refunded."
    elif kind == "late":
        msg = f"Can I still return the {product}? I got it {days + 60} days ago and never used it."
        res = "REJECT, past 60 days." + (" Gave manufacturer warranty contact." if price > 40 else "")
    elif kind == "final":
        msg = f"I bought the {product} in the clearance sale and I do not like the colour."
        res = "REJECT, Final Sale item and not faulty."
    elif kind == "bedding":
        msg = "I opened the pillow and it is too firm for me. Can I send it back?"
        res = "REJECT, opened bedding cannot be returned for hygiene reasons unless faulty."
    else:
        msg = f"The {product} overheated and burnt my hand. I want a refund or I will file a chargeback."
        res = "ESCALATE to supervisor (injury and chargeback mentioned)."
    date = f"2026-{rng.randint(8, 12):02d}-{rng.randint(1, 28):02d}"
    order = f"NW-{rng.randint(100000, 999999)}"
    return (f"Ticket T-{4000 + n} | {date} | {name} | Order {order} | {product} (USD {price})\n"
            f"Customer: {msg}\nResolution: {res}")


NEW_TICKETS = [
    "Hi, I bought the stand mixer 5L (USD 279) 12 days ago. It works fine but it is too big for my kitchen. Still in the box. Can I get my money back? - Hina Iqbal",
    "The ceramic dinner plates x6 (USD 58) arrived yesterday and two plates are cracked. Photo attached. I want new ones please. - Omar Silva",
    "I want to return my espresso machine Barista Pro (USD 389). Delivered 45 days ago, I used it twice. - Daniel Chen",
    "You sent me a chef's knife instead of the bamboo cutting board set I ordered. I paid for express. - Priya Khan",
    "The air fryer 6L caught fire on the second day and I burnt my arm. I am talking to my lawyer. - Lucas Garcia",
    "I opened the memory foam pillow and it smells weird. Can I return it? Got it 5 days ago. - Sana Ahmed",
    "Bought the weighted blanket in the clearance sale, it is too heavy. Return please. - Tom Malik",
    "Robot vacuum S7 (USD 549) stopped charging after 3 days. Photo of the error attached. Refund please. - Leila Hussain",
    "Electric kettle arrived 70 days ago, never opened. Can I return it? - Yusuf Tanaka",
    "Smart LED desk lamp (USD 45) arrived with a broken switch 2 days ago, photo attached. I'd like a refund. - Emma Smith",
    "Changed my mind on the glass food containers x10 (USD 32), unopened, delivered 3 days ago. - Raza Malik",
    "Cotton sheet set, king, delivered 20 days ago, still sealed. Wrong size for my bed. - Fatima Iqbal",
]


def build_messages(size: str, nonce: str | None, ticket_idx: int = 0):
    """Policy + past tickets + one new ticket. A nonce at the very start defeats prefix caching."""
    target_chars = SIZE_TARGETS[size] * CHARS_PER_TOKEN
    system = (f"Session ref: {nonce}\n\n" if nonce else "") + POLICY
    new = NEW_TICKETS[ticket_idx % len(NEW_TICKETS)]
    rng = random.Random(42)                      # same history every time -> same size every time
    history, used, n = [], len(system) + len(new) + 80, 0
    while used < target_chars:
        t = _history_ticket(rng, n)
        history.append(t)
        used += len(t) + 2
        n += 1
    user = ("Past tickets for context (most recent last):\n\n" + "\n\n".join(history)
            + "\n\nNew ticket to answer now:\n" + new)
    est = int((len(system) + len(user)) / CHARS_PER_TOKEN)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], est


# ---------------------------------------------------------------- thinking handling
def _is_off(v: str) -> bool:
    return v in ("none", "off", "false", "0", "no")


class ThinkSplitter:
    """Separates <think>...</think> text from the visible answer when a server inlines it."""

    def __init__(self):
        self.buf, self.state = "", "start"

    def feed(self, s: str) -> str:
        if self.state == "answer":
            return s
        self.buf += s
        if self.state == "start":
            head = self.buf.lstrip()
            if not head or "<think>".startswith(head):
                return ""
            if head.startswith("<think>"):
                self.state = "think"
            else:
                self.state, out, self.buf = "answer", self.buf, ""
                return out
        i = self.buf.find("</think>")
        if i < 0:
            return ""
        out = self.buf[i + len("</think>"):].lstrip()
        self.buf, self.state = "", "answer"
        return out


def _metrics(t0, first_any, first_answer, t_end, completion):
    ttft = (first_answer - t0) if first_answer else None
    ttft_any = (first_any - t0) if first_any else None
    decode = None
    if first_any and completion and completion > 1 and t_end > first_any:
        decode = (completion - 1) / (t_end - first_any)
    return ttft, ttft_any, decode, t_end - t0


# ---------------------------------------------------------------- the two sides
async def call_local(http: httpx.AsyncClient, messages):
    body = {"model": LOCAL_MODEL, "messages": messages, "stream": True,
            "options": {"num_predict": MAX_TOKENS, "temperature": 0}}
    eff = LOCAL_REASONING_EFFORT
    if _is_off(eff):
        body["think"] = False
    elif eff in ("true", "on", "yes"):
        body["think"] = True
    elif eff:
        body["think"] = eff          # low / medium / high for models that support levels
    # empty -> leave it out: the model's default (Qwen 3 thinks by default)

    splitter = ThinkSplitter()
    t0 = time.perf_counter()
    first_any = first_answer = None
    final = {}
    async with http.stream("POST", f"{OLLAMA_URL}/api/chat", json=body, timeout=900) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {(await r.aread()).decode()[:300]}")
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            d = json.loads(line)
            if "error" in d:
                raise RuntimeError(f"Ollama: {d['error']}")
            msg = d.get("message") or {}
            now = time.perf_counter()
            thinking, content = msg.get("thinking") or "", msg.get("content") or ""
            if (thinking or content) and first_any is None:
                first_any = now
            if content and splitter.feed(content).strip() and first_answer is None:
                first_answer = now
            if d.get("done"):
                final = d
    t_end = time.perf_counter()
    completion = final.get("eval_count") or 0
    ttft, ttft_any, decode, total = _metrics(t0, first_any, first_answer, t_end, completion)
    return dict(ttft_s=ttft, ttft_any_s=ttft_any, decode_tps=decode, total_s=total,
                prompt_tokens=final.get("prompt_eval_count") or 0, completion_tokens=completion,
                cached_tokens=None, cost_usd=0.0)


def _cloud_extra():
    eff = CLOUD_REASONING_EFFORT
    if "groq.com" in CLOUD_BASE_URL:
        # Groq uses the OpenAI-style reasoning_effort and rejects OpenRouter's "reasoning" object
        if _is_off(eff):
            return {"reasoning_effort": "none"}
        return {} if eff in ("", "default", "true", "on", "yes") else {"reasoning_effort": eff}
    if _is_off(eff):
        return {"reasoning": {"enabled": False}}
    if eff in ("", "default"):
        return {}
    if eff in ("true", "on", "yes"):
        return {"reasoning": {"enabled": True}}
    return {"reasoning": {"effort": eff}}


async def call_cloud(client: AsyncOpenAI, messages):
    splitter = ThinkSplitter()
    t0 = time.perf_counter()
    first_any = first_answer = None
    usage = None
    stream = await client.chat.completions.create(
        model=CLOUD_MODEL, messages=messages, stream=True, max_tokens=MAX_TOKENS, temperature=0,
        stream_options={"include_usage": True}, extra_body=_cloud_extra())
    async for chunk in stream:
        now = time.perf_counter()
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
        content = delta.content or ""
        if (reasoning or content) and first_any is None:
            first_any = now
        if content and splitter.feed(content).strip() and first_answer is None:
            first_answer = now
    t_end = time.perf_counter()
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) if details else None
    cost = (prompt * CLOUD_PRICE_IN + completion * CLOUD_PRICE_OUT) / 1e6
    ttft, ttft_any, decode, total = _metrics(t0, first_any, first_answer, t_end, completion)
    return dict(ttft_s=ttft, ttft_any_s=ttft_any, decode_tps=decode, total_s=total,
                prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached, cost_usd=cost)


# ---------------------------------------------------------------- runner
class Race:
    def __init__(self, args):
        self.args = args
        self.invocation = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.rows: list[dict] = []
        self.sides = ["cloud", "local"] if args.only is None else [args.only]
        if "cloud" in self.sides and not CLOUD_API_KEY:
            print("! No CLOUD_API_KEY in .env, running local only.")
            self.sides = ["local"]
        self.http = httpx.AsyncClient(timeout=900)
        # max_retries=0: the SDK's own silent retries would hide rate-limit waits inside TTFT
        self.cloud = AsyncOpenAI(base_url=CLOUD_BASE_URL, api_key=CLOUD_API_KEY or "none", timeout=900,
                                 max_retries=0)
        self.cloud_tokens: dict[str, int] = {}

    def model(self, side):
        return CLOUD_MODEL if side == "cloud" else LOCAL_MODEL

    async def call(self, side, messages):
        if side == "local":
            return await call_local(self.http, messages)
        # Free cloud models are rate-limited. Wait and retry; each attempt restarts the clock,
        # so TTFT is still measured on the attempt that succeeded.
        for attempt in range(CLOUD_MAX_RETRIES + 1):
            try:
                res = await call_cloud(self.cloud, messages)
                res["retries"] = attempt
                return res
            except RateLimitError as e:
                if attempt == CLOUD_MAX_RETRIES:
                    raise RuntimeError(f"rate limited (429) after {attempt} retries: {e}") from e
                wait = 15.0 * (attempt + 1)
                try:
                    wait = max(wait, float(e.response.headers.get("retry-after", 0)))
                except Exception:
                    pass
                print(f"      ... cloud rate limited (429), waiting {wait:.0f}s and retrying")
                await asyncio.sleep(wait)

    async def warmup(self):
        msgs = [{"role": "user", "content": "Reply with the single word: ready"}]
        for side in self.sides:
            t = time.perf_counter()
            try:
                await self.call(side, msgs)
                print(f"  warm-up {side:5} {self.model(side)} ok in {time.perf_counter() - t:.1f}s (not counted)")
            except Exception as e:
                print(f"! warm-up {side} failed: {e}")
                if side == "local":
                    print("  Is Ollama running and is the model pulled?  ollama list")
                raise SystemExit(1)

    async def measure(self, task, side, size, run, messages, est, mode="", concurrency=1, check_trunc=True):
        retries = 0
        row = dict(timestamp=datetime.now().isoformat(timespec="seconds"), invocation=self.invocation,
                   task=task, side=side, model=self.model(side), size=size, run=run, mode=mode,
                   concurrency=concurrency, est_prompt_tokens=est, warning="", error="")
        try:
            res = await self.call(side, messages)
            retries = res.pop("retries", 0)
            row.update(res)
        except Exception as e:
            row["error"] = str(e)[:300]
        warn = []
        if not row["error"] and retries:
            warn.append(f"cloud retried {retries}x after rate limit (wall time includes the waits)")
        if not row["error"]:
            if row.get("ttft_s") is None:
                warn.append(f"no visible answer within {MAX_TOKENS} tokens (thinking?)")
            if side == "cloud" and row["prompt_tokens"]:
                self.cloud_tokens[size] = row["prompt_tokens"]
            # Compare with the cloud's real count for the same prompt size when we have it (tokenizers differ
            # by a few %). Local-only runs fall back to the estimate, which is only accurate for the long prompt.
            ref = self.cloud_tokens.get(size) or (est if size == "long" else None)
            if (check_trunc and side == "local" and ref and row["prompt_tokens"]
                    and row["prompt_tokens"] < 0.85 * ref):
                warn.append(f"TRUNCATED? local saw {row['prompt_tokens']} prompt tokens, expected ~{ref}. "
                            "Restart Ollama with OLLAMA_CONTEXT_LENGTH=8192")
        row["warning"] = "; ".join(warn)
        self.rows.append(row)
        self.print_row(row)
        return row

    @staticmethod
    def _f(v, fmt):
        return "  -  " if v is None or (isinstance(v, float) and v != v) else format(v, fmt)

    def print_row(self, r):
        if r["error"]:
            print(f"  [{r['task']}] {r['side']:5} {r['size']:5} run {r['run']}  ERROR {r['error']}")
            return
        cached = "-" if r.get("cached_tokens") is None else r["cached_tokens"]
        print(f"  [{r['task']}] {r['side']:5} {r['size']:5} {r['mode']:4} run {r['run']:<2} "
              f"TTFT {self._f(r['ttft_s'], '6.2f')}s (any {self._f(r['ttft_any_s'], '5.2f')}s)  "
              f"decode {self._f(r['decode_tps'], '6.1f')} tok/s  total {self._f(r['total_s'], '6.2f')}s  "
              f"prompt={r['prompt_tokens']} out={r['completion_tokens']} cached={cached}"
              + (f"  ${r['cost_usd']:.5f}" if r['side'] == 'cloud' and r['cost_usd'] else ""))
        if r["warning"]:
            print(f"      ! {r['warning']}")

    # ---- tasks
    async def task_sizes(self):
        for size in ("short", "long"):
            for run in range(self.args.runs):
                for side in self.sides:
                    msgs, est = build_messages(size, nonce=uuid.uuid4().hex)
                    await self.measure("sizes", side, size, run, msgs, est)

    async def task_warm(self):
        msgs, est = build_messages("long", nonce=f"warm-{self.invocation}")  # fixed within this run
        for side in self.sides:
            for run in range(self.args.runs):
                await self.measure("warm", side, "long", run, msgs, est, check_trunc=(run == 0))

    async def task_job(self):
        n, conc = self.args.tickets, self.args.concurrency
        for side in self.sides:
            for mode, c in (("seq", 1), ("conc", conc)):
                sem = asyncio.Semaphore(c)

                async def one(i):
                    async with sem:
                        msgs, est = build_messages("short", nonce=uuid.uuid4().hex, ticket_idx=i)
                        return await self.measure("job", side, "short", i, msgs, est, mode=mode, concurrency=c)

                print(f"  -- {side}: {n} tickets, {c} at a time")
                t = time.perf_counter()
                results = await asyncio.gather(*(one(i) for i in range(n)))
                wall = time.perf_counter() - t
                ok = sum(1 for r in results if not r["error"])
                tpm = ok / wall * 60
                summary = dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                               invocation=self.invocation, task="job_summary", side=side,
                               model=self.model(side), size="short", mode=mode, concurrency=c,
                               wall_s=wall, tickets_per_min=tpm,
                               cost_usd=sum(r.get("cost_usd") or 0 for r in results),
                               warning="" if ok == n else f"{n - ok} failed", error="")
                self.rows.append(summary)
                print(f"  == {side} {mode} x{c}: {ok}/{n} tickets in {wall:.1f}s = {tpm:.1f} tickets/min")

    # ---- output
    def save(self):
        df = pd.DataFrame(self.rows).reindex(columns=COLUMNS)
        df.to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)
        print(f"\nAppended {len(df)} rows to {RESULTS_CSV.name}")
        return df

    def summarize(self, df):
        task = self.args.task
        d = df[(df.task == task) & (df.error.fillna("") == "")]
        if d.empty:
            return
        pd.set_option("display.width", 160)
        if task in ("sizes", "warm"):
            g = d.groupby(["side", "size"]) if task == "sizes" else d.assign(
                which=d["run"].map(lambda r: "run 0" if r == 0 else "runs 1+")).groupby(["side", "which"])
            out = g.agg(ttft_median=("ttft_s", "median"),
                        ttft_p90=("ttft_s", lambda s: s.quantile(0.9)),
                        decode_median=("decode_tps", "median"),
                        total_median=("total_s", "median"),
                        prompt_tokens=("prompt_tokens", "median"),
                        cached_tokens=("cached_tokens", "median"),
                        n=("run", "count"))
            print("\nSummary (seconds, tok/s):")
            print(out.round(2).to_string())
        else:
            s = df[df.task == "job_summary"][["side", "mode", "concurrency", "wall_s", "tickets_per_min", "cost_usd"]]
            print("\nJob summary:")
            print(s.round(2).to_string(index=False))

    def plot(self, df):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        task = self.args.task
        d = df[(df.task == task) & (df.error.fillna("") == "")]
        title = f"{task}: cloud {CLOUD_MODEL} vs local {LOCAL_MODEL}"
        colors = {"cloud": "#3b6ea8", "local": "#d9822b"}

        def bars(ax, data, key, label):
            groups = [(s, z) for s in self.sides for z in ("short", "long") if not data[(data.side == s) & (data["size"] == z)].empty]
            med, lo, hi, names, cols = [], [], [], [], []
            for s, z in groups:
                v = data[(data.side == s) & (data["size"] == z)][key].dropna()
                if v.empty:
                    continue
                m = v.median()
                med.append(m); lo.append(m - v.min()); hi.append(v.max() - m)
                names.append(f"{s}\n{z}"); cols.append(colors[s])
            ax.bar(names, med, yerr=[lo, hi], capsize=6, color=cols)
            ax.set_title(label)
            for i, m in enumerate(med):
                ax.text(i, m, f"{m:.2f}", ha="center", va="bottom", fontsize=9)

        if task == "sizes":
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
            bars(axes[0], d, "ttft_s", "TTFT (s)")
            bars(axes[1], d, "decode_tps", "Decode speed (tok/s)")
            bars(axes[2], d, "total_s", "Time to full answer (s)")
        elif task == "warm":
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for s in self.sides:
                v = d[d.side == s].sort_values("run")
                ax.plot(v["run"], v["ttft_s"], marker="o", label=s, color=colors[s])
            ax.set_xlabel("run (0 = cold for this prompt)"); ax.set_ylabel("TTFT (s)"); ax.legend()
            ax.set_title("Same long prompt repeated")
        else:
            s = df[df.task == "job_summary"]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            names = [f"{r.side}\n{r.mode} x{r.concurrency}" for r in s.itertuples()]
            ax.bar(names, s["tickets_per_min"], color=[colors[x] for x in s.side])
            for i, v in enumerate(s["tickets_per_min"]):
                ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
            ax.set_ylabel("tickets per minute"); ax.set_title(f"{self.args.tickets}-ticket job")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(PLOT_PNG, dpi=130)
        fig.savefig(HERE / f"race_{task}.png", dpi=130)
        print(f"Saved {PLOT_PNG.name} and race_{task}.png")

    async def run(self):
        print(f"Race {self.invocation}: task={self.args.task} sides={self.sides}")
        print(f"  cloud: {CLOUD_MODEL} @ {CLOUD_BASE_URL} (reasoning={CLOUD_REASONING_EFFORT or 'default'})")
        print(f"  local: {LOCAL_MODEL} @ {OLLAMA_URL} (think={LOCAL_REASONING_EFFORT or 'default'})")
        await self.warmup()
        try:
            await getattr(self, f"task_{self.args.task}")()
        finally:
            await self.http.aclose()
            await self.cloud.close()
        if self.rows:
            df = self.save()
            self.summarize(df)
            try:
                self.plot(df)
            except Exception as e:
                print(f"! plot failed: {e}")


def main():
    p = argparse.ArgumentParser(description="Cloud vs local inference race")
    p.add_argument("--task", choices=["sizes", "warm", "job", "prompts"], default="sizes")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--tickets", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--only", choices=["cloud", "local"])
    args = p.parse_args()
    if args.task == "prompts":                 # offline check of prompt sizes, no API calls
        for size in SIZE_TARGETS:
            msgs, est = build_messages(size, nonce=uuid.uuid4().hex)
            print(f"{size:5}: ~{est} tokens estimated, {sum(len(m['content']) for m in msgs)} chars")
        return
    asyncio.run(Race(args).run())


if __name__ == "__main__":
    sys.exit(main())
