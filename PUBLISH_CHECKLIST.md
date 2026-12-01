# GitHub Publish Checklist

## 1. Safety sweep (already done, re-verify)
```bash
git ls-files | grep -E "vast_api_key|vast_ed25519$"   # must print NOTHING
grep -r "7e23dfae" --include="*.md" --include="*.py" .  # API key string must not appear
```
- `.vast_api_key` and `vast_ed25519` (private key) are gitignored ✓
- `vast_ed25519.pub` (public key) is safe to publish ✓

## 2. Create the GitHub repo
Suggested name: `qwen3-inference-optimization`
Description: *Benchmarking Qwen3 inference like a production team: vLLM vs SGLang, AWQ/GPTQ INT4, a custom Triton kernel — every claim a reproducible CSV. Total cost: $13.*

With GitHub CLI (`brew install gh` if needed):
```bash
gh auth login                       # one-time, browser flow
gh repo create qwen3-inference-optimization --public --source=. --push
```
Or via github.com: New repository → Public → **do NOT** add README/license
(we have ours) → then:
```bash
git remote add origin git@github.com:<your-username>/qwen3-inference-optimization.git
git branch -M main
git push -u origin main
```

## 3. After pushing
- [ ] Repo **Topics**: `llm-inference`, `vllm`, `sglang`, `triton`, `quantization`, `qwen`, `cuda`, `benchmarking`
- [ ] **About** section: paste the description + (later) video link
- [ ] Skim the repo page like a stranger: does the TL;DR land in 30 seconds?
- [ ] Pin nothing yet; confirm CSVs render as tables on github.com

## 4. Video
- [ ] Record per `VIDEO_SCRIPT.md` (needs one live A100 session, ~$1)
- [ ] Upload to YouTube (unlisted or public), Bilibili mirror for China audience
- [ ] Link it at the top of README (edit, commit, push)

## 5. Announce (optional but multiplies value)
- [ ] LinkedIn post: TL;DR + kernel result + repo link
- [ ] X/Twitter thread with the 4 finding tables
- [ ] Resume bullets (draft):
  - "Benchmarked vLLM vs SGLang serving Qwen3-8B/14B on A100; built a reproducible
    concurrency-sweep harness (TTFT/QPS/tokens·s), all results CSV-tagged by config"
  - "Measured AWQ/GPTQ INT4 quantization: 2.6x memory reduction, 2x single-user
    speedup, zero loss on a 20-question quality gate; found quantized 14B ≈ FP16 8B
    quality at 38% less memory"
  - "Wrote a fused residual-add+RMSNorm Triton kernel, verified to 2.4e-6,
    6.9x faster than eager PyTorch at 73% of A100 peak memory bandwidth"

## 6. Standing rules (unchanged)
- Any new result → README + PROGRESS.md in the same session, then commit
- GPU work ends with `./teardown.sh`, no exceptions
