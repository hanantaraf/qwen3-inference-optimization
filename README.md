# Qwen3 Inference Optimization on A100

**Case study:** [English](case-studies/qwen3-inference-optimization-en.md) · [中文](case-studies/qwen3-inference-optimization-zh.md)

**Technical article:** [Quantization Is Not a Checkbox / 量化不是勾选项](articles/quantization-quality-gates-en-zh.md) — bilingual quality gates for reproducible Qwen3 quantization decisions.

**[▶ Watch the 3-minute narrated demo on YouTube](https://youtu.be/3VNvvRVDQBs)** (mirrors: [Bilibili](https://www.bilibili.com/video/BV1M1CGzVEwm/), in-repo [demo_video.mp4](demo_video.mp4)) — every number in it comes from this repo's CSVs.

Benchmarking and optimizing LLM inference the way production teams do it:
vLLM vs SGLang, FP16 vs AWQ/GPTQ INT4, custom Triton kernels, and speculative
decoding — every claim backed by a reproducible CSV.

**Model:** Qwen3-8B (Alibaba) · **Hardware:** 1x NVIDIA A100 80GB (rented, ~$0.87/hr)
**Total project cost so far:** under $13

> **TL;DR:** Qwen3-8B on one A100 serves 32 concurrent users at 2,447 tok/s
> (TTFT < 100 ms). INT4 quantization (AWQ/GPTQ) doubles single-user speed and
> cuts weight memory 2.6x with zero quiz-score loss — and a quantized 14B
> matches FP16 8B quality at 38% less memory. Plus a hand-written Triton
> kernel (fused add+RMSNorm) proven correct to 2.4e-6, running 6.9x faster
> than eager PyTorch at 73% of A100 peak bandwidth. All reproducible:
> one command to rent, one to benchmark, one CSV per claim.

---

## Results so far

### Week 1 baseline — vLLM 0.34.0, Qwen3-8B FP16, A100 80GB PCIe

Concurrency sweep, 128 output tokens per request (`ignore_eos` for fixed length,
warmup excluded), prefix caching at engine default:

| Concurrency | QPS | Aggregate tok/s | TTFT p50 | TTFT p95 | Per-request tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.67 | 86 | 0.021 s | 0.021 s | 86 |
| 2 | 1.33 | 170 | 0.038 s | 0.047 s | 85 |
| 4 | 2.64 | 338 | 0.038 s | 0.052 s | 85 |
| 8 | 5.19 | 664 | 0.055 s | 0.061 s | 83 |
| 16 | 9.99 | 1,278 | 0.082 s | 0.097 s | 80 |
| 32 | 18.84 | **2,412** | 0.113 s | 0.136 s | 76 |

**Takeaway:** vLLM's continuous batching scales aggregate throughput ~28x from
1→32 concurrent requests while per-request speed drops only 12% (86→76 tok/s)
and TTFT stays under 150 ms. The classic throughput/latency trade-off, measured.

Raw data: [`baseline_vllm_qwen3-8b_a100.csv`](baseline_vllm_qwen3-8b_a100.csv)
(re-run with the final harness reproduced wall times within 0.2% — see
`bench_vllm_Qwen_Qwen3-8B_fp16_*.csv`.)

### Week 2 — Quantization: AWQ vs GPTQ INT4, plus Qwen3-14B-AWQ

Same A100, same harness. Quality measured with a 20-question auto-graded quiz
and a fixed 188-token pseudo-perplexity sample **before every model swap** —
quality is never sacrificed silently.

| Config | Weights | Quiz | PPL ↓ | tok/s (1 user) | tok/s (32 users) | TTFT p50 @32 |
|---|---:|---:|---:|---:|---:|---:|
| 8B FP16 | 15.44 GB | 20/20 | **1.899** | 86 | 2,447 | 0.092 s |
| 8B AWQ (official) | 5.91 GB | 20/20 | 2.388 | **173** | 3,948 | 0.099 s |
| 8B GPTQ-Int4 (community) | 5.91 GB | 20/20 | 2.550 | 172 | 3,966 | 0.096 s |
| **14B AWQ (official)** | 9.64 GB | 20/20 | **1.911** | 122 | 2,558 | 0.161 s |

**Findings:**

1. **Quantize a bigger model > run a smaller one at FP16.** 14B-AWQ matches
   8B-FP16 quality (PPL 1.911 vs 1.899) at 38% less weight memory and 1.4x
   faster single-user decode.
2. **INT4 is faster, not just smaller** — decode is memory-bandwidth bound, so
   4x less weight data ≈ 2x single-user speed (86→173 tok/s), tapering to 1.6x
   at concurrency 32 where compute becomes the bottleneck.
3. **AWQ ≈ GPTQ in speed; AWQ slightly better quality** (PPL 2.388 vs 2.550),
   consistent with AWQ's dominance in production job postings.
4. **Plan correction (kept for honesty):** Alibaba ships official AWQ quants but
   no official GPTQ-Int4 for Qwen3-8B — the GPTQ row uses the best community
   quant (JunHowie, 1k+ downloads) and says so.

Raw data: `bench_vllm_Qwen_Qwen3-8B-AWQ_awq_*.csv`,
`bench_vllm_JunHowie_Qwen3-8B-GPTQ-Int4_gptq_*.csv`,
`bench_vllm_Qwen_Qwen3-14B-AWQ_awq_*.csv`,
quality: `quality_{fp16,awq,gptq,14b_awq}.json`

### Week 3 — Custom Triton kernel: fused residual-add + RMSNorm

Every transformer layer does `hidden += sublayer(x)` followed by RMSNorm — as
eager PyTorch that is **11 separate CUDA kernel launches**. We wrote one fused
Triton kernel ([`triton_kernels.py`](triton_kernels.py)) that does both in a
single pass over memory.

**Correctness first** ([`test_triton.py`](test_triton.py)): matches the eager
reference to **2.4e-6** (contract: 1e-5) in fp32, sub-ulp parity in bf16, plus
edge shapes. Notable debugging story: the first bf16 "failure" was the *test's*
fault — it compared bf16-stored output against an fp32 reference; the fix
(compare against bf16-rounded reference, ~1-ulp tolerance) is documented in the
test itself.

**Speed** ([`bench_triton.py`](bench_triton.py), A100 80GB PCIe, hidden=4096, bf16):

| Tokens | Eager (11 kernels) | Fused (1 kernel) | Speedup | Fused bandwidth |
|---:|---:|---:|---:|---:|
| 1 | 39.2 µs | 7.5 µs | **5.2x** | 4 GB/s |
| 128 | 60.1 µs | 9.4 µs | 6.4x | 448 GB/s |
| 512 | 95.0 µs | 17.9 µs | 5.3x | 939 GB/s |
| 4096 | 617.7 µs | 89.8 µs | **6.9x** | **1,495 GB/s** |

1,495 GB/s ≈ **73% of the A100's peak memory bandwidth** — the kernel is
memory-bound and nearly saturating the hardware, which is the correct end state
for a bandwidth-bound op. `torch.profiler` confirms the mechanism visually:
11 kernel launches → **1** (see `bench_triton_full.txt`). Kept standalone by
design: vLLM's production kernels are too tuned to beat — the point is proving
the skill, not patching the engine.

Raw data: `bench_triton_20261201_212210.csv`, `bench_triton_full.txt`

### Week 4 — Engine race, speculative decoding, prefix caching

All on the **same A100, same harness, Qwen3-8B FP16** — only one variable moves
per row. SGLang 1.0.0 vs vLLM 0.34.0:

| Config | tok/s @1 | tok/s @8 | tok/s @32 | TTFT @1 | TTFT @32 |
|---|---:|---:|---:|---:|---:|
| vLLM (prefix caching on) | **85.0** | 645 | **2,427** | **0.022 s** | **0.099 s** |
| SGLang 1.0.0 | 64.4 | 649 | 2,405 | 0.039 s | 0.110 s |

**Dead heat at scale, vLLM ahead on latency-sensitive single-stream** (−24%
tok/s and ~2x TTFT for SGLang at concurrency 1). At 32 users the engines are
within 1% of each other — the GPU, not the framework, is the bottleneck there.

**Speculative decoding (n-gram, vLLM):** +4.6% at concurrency 1 (85.0→88.9
tok/s) but **−42% at concurrency 32** (2,427→1,407 tok/s). The mechanism:
speculation burns compute on draft tokens that batching would otherwise fill
with real requests. Verdict: a latency tool for low-traffic serving, a
throughput tax at scale — measured, not assumed.

**Prefix caching — the two-experiment story:**

1. *First measurement (8 short distinct prompts):* ON vs OFF differed by <1%.
   An honest negative result: prefix caching can't help when nothing is shared.
2. *Proper experiment (~500-token shared system prompt, harness extended with
   `--shared-prefix`):*

| Concurrency | TTFT ON | TTFT OFF | Speedup | tok/s ON | tok/s OFF |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.024 s | 0.065 s | 2.7x | 85 | 82 |
| 8 | 0.046 s | 0.272 s | 5.9x | 631 | 514 |
| 32 | 0.088 s | 0.445 s | **5.1x** | **2,226** | 1,220 |

Up to **6.8x lower TTFT** and **1.8x throughput at 32 users** — but only when
workloads share long prefixes (chat system prompts, RAG contexts, agent loops).
Both experiments are in the repo; the negative result is kept on purpose.

Raw data: `bench_vllm_*20261201_21*.csv`, `bench_sglang_*.csv`,
`prefix_on.csv`, `prefix_off.csv`

## Reproduce

Requires a [Vast.ai](https://vast.ai) account with ~$10 credit, an API key in
`.vast_api_key`, and an SSH keypair `vast_ed25519` (`ssh-keygen -t ed25519`).

```bash
./setup.sh        # rents cheapest verified 1x A100 80GB, installs vLLM,
                  # downloads Qwen3-8B, starts the server (~10 min, ~$0.15)
ssh -i vast_ed25519 -p <port> root@<ip> 'python3 /root/benchmark.py'
./teardown.sh     # destroys the instance — stops billing
```

Full environment is frozen in [`environment.txt`](environment.txt) and
[`requirements-freeze.txt`](requirements-freeze.txt) (Ubuntu 24.04, driver
615.71.09, CUDA 13.0, torch 2.14.0, vllm 0.34.0, flashinfer 0.7.3, triton 3.8.0).

## Repo layout

| File | What it is |
|---|---|
| `benchmark.py` | The harness. Measures TTFT / latency / tok/s / QPS at concurrency 1–32; one variable at a time; every CSV row tagged with engine, version, GPU, quantization, prefix-caching state |
| `quality_check.py` | Quality gate: 20-question auto-graded quiz + fixed-sample pseudo-perplexity; run before/after every quantization |
| `triton_kernels.py`, `test_triton.py`, `bench_triton.py` | Week 3: fused add+RMSNorm kernel, correctness proof, and profiler-backed benchmark |
| `setup.sh` / `teardown.sh` | One-command rent→serve and destroy, via the Vast.ai API (deterministic — the web UI's offer list re-sorts under your mouse) |
| `vast_search.py` | Finds the cheapest verified 1x A100 80GB offer |
| `environment.txt`, `requirements-freeze.txt` | Frozen software/hardware environment |
| `bench_*.csv`, `quality_*.json` | Raw data for every config (Week 1 baseline + Week 2 quantization matrix) |
| `PROGRESS.md` | Lab notebook: every command, failure, and fix, dated |

## Roadmap

- [x] **Week 1** — Baseline: vLLM + Qwen3-8B FP16 on A100, harness + CSV discipline
- [x] **Week 2** — Quantization: AWQ + GPTQ INT4 measured for memory, speed AND quality (20-question quiz + pseudo-perplexity); stretch achieved: Qwen3-14B-AWQ on the same GPU
- [x] **Week 3** — Custom Triton kernel: fused add+RMSNorm, correct to 2.4e-6, 5.2–6.9x faster than eager, 73% of A100 peak bandwidth, profiled (11 kernels → 1)
- [x] **Week 4** — SGLang vs vLLM (dead heat at scale, vLLM wins single-stream); speculative decoding measured (+4.6% @1, −42% @32); prefix caching proven (negative result, then 5–7x TTFT win with shared prefixes)

## Methodology rules

1. One variable changes at a time — everything else is pinned in the CSV row.
2. Warmup runs are never recorded.
3. `ignore_eos` + fixed `max_tokens` so output length can't confound timing.
4. Quality is never sacrificed silently — every quantization is paired with a quality test.
5. Every machine is smoke-tested before real work and destroyed when idle.
6. **Documentation is part of the deliverable, not an afterthought** — every result lands in the README and PROGRESS.md in the same session it is produced. (Standing rule set by the owner, 2026-11-30.)
7. **The last action of every session is `./teardown.sh`** — no exceptions. An idle night cost $8; re-renting costs 1 command and 5 minutes. (Lesson paid for on 2026-12-01.)
