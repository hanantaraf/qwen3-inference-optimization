# Qwen3 Inference Optimization on A100

[中文版本](qwen3-inference-optimization-zh.md) · [Project repository](../../README.md) · [Narrated demo](https://youtu.be/3VNvvRVDQBs)

**Technical rigor · Reproducible benchmarks · Developer education**

## Executive summary

Designed a four-week, one-variable-at-a-time study of Qwen3 serving, quantization, caching, decoding, and a custom Triton kernel on one rented A100. Published the methods, raw CSVs, tests, narrated demo, and bilingual hands-on lessons so the engineering trade-offs can be inspected rather than taken on trust.

## Problem

Deployment advice often compares unlike configurations or hides quality trade-offs. This project used fixed hardware, explicit quality checks, raw data, and documented negative results to support defensible engineering choices.

## What I built

- A concurrency harness for TTFT, QPS, and tokens/s, with fixed output lengths, warmups excluded, a pinned environment, and CSV evidence for every configuration.
- Controlled comparisons of vLLM and SGLang; FP16 and AWQ/GPTQ INT4; prefix caching and speculative decoding.
- A fused residual-add + RMSNorm Triton kernel with correctness tests and profiling evidence.
- A public lab notebook, reproduction scripts, narrated demo, and three English–Chinese Enablement Kit lessons.

## Measured evidence

| Experiment | Observed result | Engineering interpretation |
|---|---|---|
| Qwen3-8B INT4 | Weight memory 15.44 → 5.91 GiB (2.6× lower); single-user decode 86 → 173 tokens/s. Quiz stayed 20/20; pseudo-PPL changed 1.899 → 2.388. | Memory and speed gains are reported together with the quality-metric change—not as universal “zero quality loss.” |
| 14B-AWQ vs 8B-FP16 | Pseudo-PPL 1.911 vs 1.899; 38% lower weight memory; 1.4× faster single-user decode. | A measured deployment option rather than a model-size assumption. |
| Custom Triton kernel | fp32 error 2.4e-6; 6.9× faster at 4,096 tokens; 1,495 GB/s, approximately 73% of A100 peak bandwidth. | Demonstrates GPU reasoning, validation, and profiling discipline. |
| Shared-prefix caching | At 32 requests with shared prefixes: 5.1× lower TTFT and 1.8× throughput. No material gain for distinct short prompts. | Keeps the boundary condition and negative result visible. |

## Role relevance

Direct evidence for developer relations, technical content, solutions engineering, and LLM-infrastructure education: experimental design, trade-off analysis, reproducible artifacts, and bilingual explanation of complex systems.

## Limits

Results come from one rented A100 and controlled tests. They are not a production SLA, Kubernetes operating experience, or independent third-party reproduction. The quiz and fixed pseudo-PPL sample are limited quality checks, not a comprehensive model evaluation.

## Direct evidence

- [Methods, raw CSVs, tests, and reproduction steps](../../README.md)
- [Narrated technical demo](https://youtu.be/3VNvvRVDQBs)
- [Enablement Kit: runnable English–Chinese developer lessons](https://github.com/hanantaraf/enablement-kit)
