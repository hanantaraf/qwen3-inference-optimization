#!/usr/bin/env python3
"""
Week 1 benchmark harness — vLLM baseline.
Measures TTFT, end-to-end latency, per-request tokens/s, aggregate throughput
and QPS at concurrency levels 1..32. One variable at a time; everything to CSV.

Usage on the instance:  python3 benchmark.py --url http://localhost:8000 --model Qwen/Qwen3-8B
"""
import argparse, asyncio, csv, json, statistics, subprocess, time
import httpx


def detect_config(url, engine, quant, prefix_caching):
    """Auto-detect engine version + GPU so every CSV row carries its config."""
    try:
        engine_version = httpx.get(f"{url}/version", timeout=10).json().get("version", "?")
    except Exception:  # noqa: BLE001
        engine_version = "?"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).decode().splitlines()[0]
    except Exception:  # noqa: BLE001
        gpu = "?"
    return {"engine": engine, "engine_version": engine_version, "gpu": gpu,
            "quantization": quant, "prefix_caching": prefix_caching}

PROMPTS = [
    "Explain what a GPU is to a 10-year-old.",
    "Write a short poem about the ocean at dawn.",
    "What are the three laws of thermodynamics? Explain each briefly.",
    "Describe the difference between TCP and UDP networking protocols.",
    "Summarize the plot of Romeo and Juliet in a few sentences.",
    "What is the capital of France and what is it famous for?",
    "Explain how a vaccine works in simple terms.",
    "Write a haiku about machine learning.",
]

async def one_request(client, url, model, prompt, max_tokens, results, idx,
                      system_prompt=None):
    """Single streaming request; records TTFT and completion stats."""
    t0 = time.perf_counter()
    ttft = None
    completion_tokens = 0
    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) \
        + [{"role": "user", "content": prompt}]
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "ignore_eos": True,          # force exactly max_tokens output -> comparable runs
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    completion_tokens = chunk["usage"]["completion_tokens"]
                    continue
                choices = chunk.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
        e2e = time.perf_counter() - t0
        results[idx] = {"ttft": ttft, "e2e": e2e, "out_tokens": completion_tokens, "error": ""}
    except Exception as e:  # noqa: BLE001
        results[idx] = {"ttft": None, "e2e": time.perf_counter() - t0, "out_tokens": 0,
                        "error": str(e)[:120]}

async def run_level(client, url, model, concurrency, n_requests, max_tokens,
                    system_prompt=None):
    """Fire n_requests with at most `concurrency` in flight; return level summary."""
    sem = asyncio.Semaphore(concurrency)
    results = [None] * n_requests

    async def worker(i):
        async with sem:
            await one_request(client, url, model, PROMPTS[i % len(PROMPTS)], max_tokens,
                              results, i, system_prompt=system_prompt)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(n_requests)))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r and not r["error"]]
    errs = [r for r in results if r and r["error"]]
    ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
    e2es = [r["e2e"] for r in ok]
    total_out = sum(r["out_tokens"] for r in ok)
    return {
        "concurrency": concurrency,
        "n_requests": n_requests,
        "errors": len(errs),
        "wall_s": round(wall, 2),
        "qps": round(len(ok) / wall, 3),
        "total_out_tokens": total_out,
        "agg_out_toks_per_s": round(total_out / wall, 1),
        "ttft_mean_s": round(statistics.mean(ttfts), 3) if ttfts else None,
        "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
        "ttft_p95_s": round(sorted(ttfts)[int(len(ttfts) * 0.95) - 1], 3) if ttfts else None,
        "e2e_mean_s": round(statistics.mean(e2es), 2) if e2es else None,
        "toks_per_s_per_req": round(statistics.mean(
            [r["out_tokens"] / r["e2e"] for r in ok if r["e2e"] > 0]), 1) if ok else None,
    }

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--levels", default="1,2,4,8,16,32")
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--quant", default="fp16", help="fp16 | awq | gptq | ...")
    ap.add_argument("--prefix-caching", default="on", help="on | off")
    ap.add_argument("--shared-prefix", default=None,
                    help="long shared system prompt — exercises prefix caching")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = detect_config(args.url, args.engine, args.quant, args.prefix_caching)
    print("config:", json.dumps(config), flush=True)

    tag = f"{args.engine}_{args.model.replace('/', '_')}_{args.quant}"
    out_path = args.out or f"/root/bench_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(timeout=600, limits=limits) as client:
        # warmup (not recorded): fills caches, CUDA graphs, etc.
        print("warmup...", flush=True)
        await asyncio.gather(*(one_request(client, args.url, args.model, PROMPTS[i % len(PROMPTS)],
                                           32, [{} for _ in range(8)], i,
                                           system_prompt=args.shared_prefix) for i in range(8)))

        rows = []
        for conc in [int(x) for x in args.levels.split(",")]:
            n = max(2 * conc, 16)
            print(f"concurrency={conc} requests={n} ...", flush=True)
            row = await run_level(client, args.url, args.model, conc, n, args.max_tokens,
                                  system_prompt=args.shared_prefix)
            row.update({"model": args.model, "max_tokens": args.max_tokens, **config})
            rows.append(row)
            print("  ", json.dumps(row), flush=True)

    fields = ["engine", "engine_version", "gpu", "model", "quantization", "prefix_caching",
              "max_tokens", "concurrency", "n_requests", "errors", "wall_s", "qps",
              "total_out_tokens", "agg_out_toks_per_s", "ttft_mean_s", "ttft_p50_s",
              "ttft_p95_s", "e2e_mean_s", "toks_per_s_per_req"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("saved:", out_path)

if __name__ == "__main__":
    asyncio.run(main())
