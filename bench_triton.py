#!/usr/bin/env python3
"""
Week 3 benchmark — fused Triton kernel vs eager PyTorch ops.

Two measurements, saved to CSV like everything else in this project:
  1. Wall-time race (do_bench) at token counts 1..4096 — the speed story
  2. torch.profiler kernel trace — kernel COUNT and bytes moved, the *why*

Run on the GPU instance:  python3 bench_triton.py
"""
import csv
import time

import torch
import triton

from triton_kernels import fused_add_rmsnorm, reference_add_rmsnorm

N = 4096          # Qwen3-8B hidden size
DTYPE = torch.bfloat16


def unfused(x, res, w):
    """The eager way: separate add, pow, mean, rsqrt, mul kernels."""
    out, _ = reference_add_rmsnorm(x, res, w)
    return out


def fused(x, res, w):
    out, _ = fused_add_rmsnorm(x, res, w)
    return out


def main():
    torch.manual_seed(0)
    w = torch.randn(N, device="cuda", dtype=DTYPE)
    rows_list = [1, 8, 32, 128, 512, 1024, 2048, 4096]

    results = []
    print(f"{'tokens':>7} {'eager us':>10} {'fused us':>10} {'speedup':>8} "
          f"{'fused GB/s':>11}")
    for rows in rows_list:
        x = torch.randn(rows, N, device="cuda", dtype=DTYPE)
        res = torch.randn(rows, N, device="cuda", dtype=DTYPE)

        ms_eager = triton.testing.do_bench(lambda: unfused(x, res, w),
                                           warmup=25, rep=100)
        ms_fused = triton.testing.do_bench(lambda: fused(x, res, w),
                                           warmup=25, rep=100)
        # bytes moved by fused kernel: read x + read res + write y + write out
        bytes_moved = 4 * rows * N * x.element_size()
        gbps = bytes_moved / (ms_fused * 1e-3) / 1e9
        results.append({
            "tokens": rows, "hidden": N, "dtype": str(DTYPE).split(".")[-1],
            "eager_ms": round(ms_eager, 4), "fused_ms": round(ms_fused, 4),
            "speedup": round(ms_eager / ms_fused, 2),
            "fused_gbs": round(gbps, 1),
        })
        r = results[-1]
        print(f"{r['tokens']:>7} {r['eager_ms']*1000:>10.1f} "
              f"{r['fused_ms']*1000:>10.1f} {r['speedup']:>7.2f}x "
              f"{r['fused_gbs']:>11.1f}")

    path = f"/root/bench_triton_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(results)
    print("saved:", path)

    # --- profiler: count kernels + confirm the memory-traffic story ---
    print("\n[torch.profiler] eager ops at 4096 tokens:")
    x = torch.randn(4096, N, device="cuda", dtype=DTYPE)
    res = torch.randn(4096, N, device="cuda", dtype=DTYPE)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        unfused(x, res, w)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8))
    with profile(activities=[ProfilerActivity.CUDA]) as prof2:
        fused(x, res, w)
    print("\n[torch.profiler] fused Triton kernel at 4096 tokens:")
    print(prof2.key_averages().table(sort_by="cuda_time_total", row_limit=8))


if __name__ == "__main__":
    main()
