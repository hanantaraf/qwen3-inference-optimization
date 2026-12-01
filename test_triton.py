#!/usr/bin/env python3
"""
Week 3 correctness proof — the Triton kernel must match the eager reference
to 1e-5 in float32 before we trust any speed number from it.

Run on the GPU instance:  python3 test_triton.py
Exits 0 only if ALL checks pass.
"""
import torch

from triton_kernels import fused_add_rmsnorm, reference_add_rmsnorm

TOL_FP32 = 1e-5     # the contract from the project plan
TOL_BF16 = 0.07     # ~1 ulp of bf16 at magnitude ~8 (bf16 has a 7-bit mantissa)


def check(name, got, want, tol):
    diff = (got - want).abs().max().item()
    ok = diff <= tol
    print(f"  {name:<28} max|diff| = {diff:.3e}  tol = {tol:.0e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    torch.manual_seed(42)
    rows, N = 512, 4096          # 4096 = Qwen3-8B hidden size
    all_ok = True

    print(f"shape: [{rows}, {N}]  (Qwen3-8B hidden size)")

    # --- float32: the strict 1e-5 contract ---
    print("\n[1] float32 inputs — strict 1e-5 contract")
    x = torch.randn(rows, N, device="cuda", dtype=torch.float32)
    res = torch.randn(rows, N, device="cuda", dtype=torch.float32)
    w = torch.randn(N, device="cuda", dtype=torch.float32)

    out_t, y_t = fused_add_rmsnorm(x, res, w)
    out_r, y_r = reference_add_rmsnorm(x, res, w)
    all_ok &= check("normalized output", out_t, out_r, TOL_FP32)
    all_ok &= check("residual stream", y_t, y_r, TOL_FP32)

    # --- bfloat16: what vLLM actually feeds layers ---
    # Honest comparison: our kernel STORES results in bf16 (like the reference
    # would be stored too), so we compare against the bf16-rounded reference.
    # bf16 has a 7-bit mantissa: at magnitude ~8, 1 ulp = 0.0625. Tolerance is
    # therefore ~1 ulp, NOT the fp32 contract — anything tighter tests the
    # storage format, not the kernel.
    print("\n[2] bfloat16 inputs — compare against bf16-rounded reference (1-ulp tolerance)")
    xb = x.bfloat16()
    resb = res.bfloat16()
    wb = w.bfloat16()
    out_tb, y_tb = fused_add_rmsnorm(xb, resb, wb)
    out_rb, y_rb = reference_add_rmsnorm(xb, resb, wb)
    all_ok &= check("normalized output", out_tb.float(),
                    out_rb.bfloat16().float(), TOL_BF16)
    all_ok &= check("residual stream", y_tb.float(),
                    y_rb.bfloat16().float(), TOL_BF16)

    # --- edge shapes: odd rows, non-power-of-2 N ---
    print("\n[3] edge shapes")
    for r2, n2 in [(1, 4096), (7, 3000), (33, 5120)]:
        x2 = torch.randn(r2, n2, device="cuda")
        res2 = torch.randn(r2, n2, device="cuda")
        w2 = torch.randn(n2, device="cuda")
        o2, y2 = fused_add_rmsnorm(x2, res2, w2)
        orf, yrf = reference_add_rmsnorm(x2, res2, w2)
        all_ok &= check(f"[{r2}, {n2}] output", o2, orf, TOL_FP32)

    print("\n" + ("ALL CHECKS PASSED — kernel is proven correct" if all_ok
                  else "FAILURES — do NOT trust benchmark numbers"))
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
