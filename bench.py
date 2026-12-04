"""Run with python bench.py --help."""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from search import agreement, blocked, dense, normalize


def pct(samples: list[float], p: float) -> float:
    return sorted(samples)[max(0, math.ceil(len(samples) * p) - 1)]


def load_input(path: Path | None, rows: int, dim: int, rng: np.random.Generator, device):
    if path:
        if path.suffix.lower() == ".fvecs":
            from fvecs import load_fvecs
            arr = load_fvecs(path)
        else:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 2 or arr.shape[0] < rows or arr.shape[1] != dim:
            raise ValueError(f"{path} must contain at least {rows} rows of dimension {dim}")
        arr = np.array(arr[:rows], dtype=np.float32, order="C", copy=True)
    else:
        arr = rng.standard_normal((rows, dim), dtype=np.float32)
    return normalize(torch.from_numpy(arr).to(device))


def trial(search, q, x, k, warmup: int, repeats: int, label: str) -> dict:
    on_cuda = q.is_cuda
    sync = (lambda: torch.cuda.synchronize(q.device)) if on_cuda else (lambda: None)
    for _ in range(warmup):
        search(q, x, k)
    sync()
    baseline = torch.cuda.memory_allocated(q.device) if on_cuda else None
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(q.device)
    times = []
    marker = torch.cuda.nvtx.range(f"search/{label}/b{len(q)}") if on_cuda else contextlib.nullcontext()
    with marker:
        for _ in range(repeats):
            start = perf_counter_ns()
            out = search(q, x, k)
            sync()
            times.append((perf_counter_ns() - start) / 1e6)
            # Do not retain the previous result while allocating the next result.
            del out
    peak = torch.cuda.max_memory_allocated(q.device) if on_cuda else None
    return {
        "p50_ms": pct(times, .50), "p95_ms": pct(times, .95),
        "queries_per_second": len(q) * 1000 * len(times) / sum(times),
        "timing": "host wall time including dispatch, allocated outputs and device synchronization",
        "gpu_input_and_existing_tensors_bytes": baseline,
        "gpu_peak_torch_allocated_bytes": peak,
        "gpu_peak_increment_torch_bytes": (peak - baseline) if on_cuda else None,
    }


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--tile-rows", type=int, default=128)
    p.add_argument("--verify-batch", type=int, default=16, help="verify this many queries per backend/batch")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--database", type=Path, help="optional .npy or .fvecs matrix")
    p.add_argument("--queries", type=Path, help="optional .npy or .fvecs matrix")
    p.add_argument("--methods", nargs="+", choices=["dense", "blocked", "triton"])
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if (min(a.n, a.dim, a.k, min(a.batch_sizes), a.chunk, a.verify_batch, a.repeats) <= 0
            or a.k > a.n or a.warmup < 1):
        p.error("check sizes; require 1 <= k <= n and positive warmup, verify batch, and repeats")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    if device.type not in ("cuda", "cpu"):
        p.error("device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable in this Python environment")
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    rng = np.random.default_rng(a.seed)
    x = load_input(a.database, a.n, a.dim, rng, device)
    queries = load_input(a.queries, max(a.batch_sizes), a.dim, rng, device)
    methods = a.methods or (["dense", "blocked", "triton"] if device.type == "cuda" else ["dense", "blocked"])
    funcs = {"dense": dense, "blocked": lambda q, x, k: blocked(q, x, k, a.chunk)}
    if "triton" in methods:
        if device.type != "cuda":
            p.error("Triton requires CUDA")
        try:
            from triton_search import fused
        except ImportError as exc:
            p.error(f"Triton backend unavailable: {exc}")
        funcs["triton"] = lambda q, x, k: fused(q, x, k, a.tile_rows)

    def package_version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    payload = {
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_compute_capability": torch.cuda.get_device_capability(device) if device.type == "cuda" else None,
        "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "triton": package_version("triton"),
        "numpy": np.__version__, "torch_cuda": torch.version.cuda, "torch_threads": torch.get_num_threads(),
        "dtype": "float32", "metric": "cosine via FP32 normalization and dot product",
        "n": a.n, "dim": a.dim, "k": a.k, "seed": a.seed, "chunk": a.chunk, "tile_rows": a.tile_rows,
        "database": str(a.database) if a.database else "synthetic Gaussian",
        "queries": str(a.queries) if a.queries else "synthetic Gaussian",
        "warmup": a.warmup, "repeats": a.repeats, "measurements": [],
    }
    for batch in a.batch_sizes:
        q = queries[:batch]
        qv = q[:a.verify_batch]
        ref = dense(qv, x, a.k)
        verified = {method: agreement(qv, x, ref, funcs[method](qv, x, a.k)) for method in methods}
        del ref
        for method in methods:
            stats = trial(funcs[method], q, x, a.k, a.warmup, a.repeats, method)
            payload["measurements"].append({
                "method": method, "batch_size": batch, "verified_queries": len(qv),
                **verified[method], **stats,
            })
    rendered = json.dumps(payload, indent=2, allow_nan=False)
    print(rendered)
    if a.json:
        a.json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

