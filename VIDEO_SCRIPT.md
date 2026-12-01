# Demo Video Script — "Qwen3 Inference Optimization on a Rented A100"

Target: **5 minutes**, one take per scene, screen recording + voiceover.
Record at 1080p, terminal font BIG (18pt+), dark theme. Silence notifications.
Tool: any screen recorder (OBS / QuickTime on Mac: Cmd+Shift+5).

---

## Scene 0 — Hook (0:00–0:25) — *show: README TL;DR on screen*

> "In four weeks, with thirteen dollars of rented GPU time, I benchmarked how to
> serve Alibaba's Qwen3 models the way production inference teams do it — and
> every number you're about to see is reproducible with three commands from this
> repo. Here's the best one: this hand-written GPU kernel runs **6.9 times
> faster than PyTorch's own operations**. Let me show you."

## Scene 1 — The setup (0:25–1:05) — *show: repo file tree, then setup.sh*

> "The whole project runs on a rented A100 — 87 cents an hour, no special
> hardware. One script rents the machine, installs vLLM, and serves Qwen3-8B."
>
> **[Type in terminal]** `./setup.sh` *(speed up the boot wait on video)*
>
> "And when I'm done, one more script destroys the machine so it stops billing."

## Scene 2 — Live inference + baseline (1:05–1:50) — *show: vLLM logs, then benchmark running*

> "The server is live. First question every inference interview asks: how fast?
> My harness measures TTFT, tokens per second, and QPS — from 1 to 32
> simultaneous users."
>
> **[Type]** `python3 benchmark.py` *(let the concurrency rows print live)*
>
> "One user: 86 tokens per second, first token in 20 milliseconds. Thirty-two
> users: almost 2,500 tokens per second — continuous batching trading a little
> per-user speed for 28x total throughput. Every row lands in a CSV, tagged with
> engine, version, GPU, and quantization, so no claim floats free of its setup."

## Scene 3 — Quantization (1:50–2:40) — *show: the Week 2 table*

> "Week two: INT4 quantization — AWQ and GPTQ. The weights shrink 2.6x... and
> the model gets FASTER, not just smaller. Why? Every token generated means
> reading every weight from memory — 4x less data, 2x the speed."
>
> "But the rule of this project is: never shrink silently. Before trusting any
> number, the quantized model had to pass a 20-question quiz and a perplexity
> check. Score: 20 out of 20, same as full precision. And my favorite finding —
> a quantized **14B** model matched the full-precision 8B's quality at 38% less
> memory. Quantize the bigger model."

## Scene 4 — The Triton kernel (2:40–3:40) — *show: test_triton.py passing, then profiler output*

> "Week three is the part most juniors never touch: a custom Triton kernel.
> Every transformer layer does a residual add followed by RMSNorm — as eager
> PyTorch, that's eleven separate kernel launches. Mine does it in one."
>
> **[Type]** `python3 test_triton.py` *(show ALL CHECKS PASSED)*
>
> "Correct to 2.4e-6 — and yes, my first test failed because the *test* was
> wrong about bfloat16 rounding. That story's in the repo too."
>
> **[Type]** `python3 bench_triton.py` *(show the speedup column + profiler: 11 kernels → 1)*
>
> "6.9x faster, at 73% of the A100's peak memory bandwidth — nearly the
> hardware limit for this operation."

## Scene 5 — Engine race + the honest negative result (3:40–4:30) — *show: Week 4 tables*

> "Final week: vLLM versus SGLang, same machine, same harness. Verdict: dead
> heat at scale — within one percent — but vLLM wins single-user latency.
> Speculative decoding? Helps one user by 5%, costs 42% of throughput at 32.
> And my favorite: prefix caching first measured as *useless* — because my
> prompts shared nothing. With a realistic shared system prompt: **five to
> seven times faster first tokens**. The negative result stayed in the repo —
> because it proves *when* the feature works."

## Scene 6 — Close (4:30–5:00) — *show: README roadmap, all boxes checked*

> "Four weeks, four measured milestones, under thirteen dollars. Everything —
> harness, kernel, data, lab notebook — is in this repo, reproducible with
> three commands. If your team serves LLMs, I'd love to talk. Links below."

---

### Recording checklist before you start
- [ ] Fresh A100 running with Qwen3-8B (via `./setup.sh`) for live scenes
- [ ] Terminal: big font, cleared scrollback, `clear` between scenes
- [ ] README open in a second window for table shots
- [ ] Practice each command once — typos on camera cost takes
- [ ] Export 1080p mp4; title: "I Benchmarked LLM Inference Like a Production Team (vLLM vs SGLang, INT4, custom Triton kernel)"
