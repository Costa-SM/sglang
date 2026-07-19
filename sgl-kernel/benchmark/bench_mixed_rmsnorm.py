"""Benchmark BF16-input, FP32-weight RMSNorm on CUDA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sgl_kernel
import torch
from torch.nn import functional as F


def _source(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(input.float(), (input.shape[-1],), weight, eps).bfloat16()


def _elapsed_ms(fn, *, warmup: int, repetitions: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repetitions):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1_000 / repetitions


def _one_case(rows: int, warmup: int, repetitions: int) -> dict:
    hidden_size = 128
    generator = torch.Generator(device="cuda").manual_seed(rows)
    input = torch.randn(
        (rows, hidden_size), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weight = torch.randn(
        hidden_size, device="cuda", dtype=torch.float32, generator=generator
    )
    bf16_weight = weight.bfloat16()
    output = torch.empty_like(input)
    eps = 1e-5

    def mixed() -> None:
        sgl_kernel.mixed_rmsnorm(input, weight, eps, out=output)

    expected = _source(input, weight, eps)
    native = sgl_kernel.rmsnorm(input, bf16_weight, eps)
    mixed_ms = _elapsed_ms(mixed, warmup=warmup, repetitions=repetitions)
    source_ms = _elapsed_ms(
        lambda: _source(input, weight, eps),
        warmup=warmup,
        repetitions=repetitions,
    )
    native_ms = _elapsed_ms(
        lambda: sgl_kernel.rmsnorm(input, bf16_weight, eps, out=output),
        warmup=warmup,
        repetitions=repetitions,
    )
    mixed()
    torch.cuda.synchronize()
    mixed_result = output.clone()
    error = (mixed_result.float() - expected.float()).abs()
    native_error = (native.float() - expected.float()).abs()
    return {
        "rows": rows,
        "hidden_size": hidden_size,
        "latency_ms": {
            "mixed_fp32_weight": mixed_ms,
            "source_fp32_materialization": source_ms,
            "native_bf16_weight": native_ms,
        },
        "error_vs_source": {
            "mixed_max_abs": float(error.max()),
            "mixed_mean_abs": float(error.mean()),
            "mixed_mismatch_count": int(torch.count_nonzero(mixed_result != expected)),
            "native_max_abs": float(native_error.max()),
            "native_mean_abs": float(native_error.mean()),
            "native_mismatch_count": int(torch.count_nonzero(native != expected)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[4096, 1_048_576],
        help="Row counts to benchmark.",
    )
    args = parser.parse_args()
    if any(rows <= 0 for rows in args.rows):
        parser.error("--rows values must be positive")
    results = [_one_case(rows, args.warmup, args.repetitions) for rows in args.rows]
    for result in results:
        latency = result["latency_ms"]
        result["speedup_vs_source"] = (
            latency["source_fp32_materialization"] / latency["mixed_fp32_weight"]
        )
    payload = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "warmup": args.warmup,
        "repetitions": args.repetitions,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
