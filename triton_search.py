"""Experimental NVIDIA CUDA kernel; PyTorch performs the final candidate merge."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from search import Result, validate


@triton.jit
def _score_tile_and_select(Q, X, SCORE, INDEX, N,
                           D: tl.constexpr, R: tl.constexpr,
                           C: tl.constexpr, K: tl.constexpr,
                           TILES: tl.constexpr):
    tile_id = tl.program_id(0)
    query_id = tl.program_id(1)
    local_row = tl.arange(0, R)
    row = tile_id * R + local_row
    col = tl.arange(0, C)
    q = tl.load(Q + query_id * D + col, col < D, other=0.0)
    x = tl.load(X + row[:, None].to(tl.int64) * D + col[None, :],
                (row[:, None] < N) & (col[None, :] < D), other=0.0)
    dots = tl.sum(x * q[None, :], axis=1)
    dots = tl.where(row < N, dots, float("-inf"))
    out = (query_id.to(tl.int64) * TILES + tile_id) * K
    # First version: repeated on-chip reduction. Independent of score-matrix VRAM.
    for j in tl.static_range(0, K):
        win = tl.argmax(dots, axis=0, tie_break_left=True)
        value = tl.max(dots, axis=0)
        tl.store(SCORE + out + j, value)
        tl.store(INDEX + out + j, tl.where(value > float("-inf"), tile_id * R + win, -1))
        dots = tl.where(local_row == win, float("-inf"), dots)


def fused(q: torch.Tensor, x: torch.Tensor, k: int, rows: int = 128) -> Result:
    validate(q, x, k)
    if not q.is_cuda:
        raise ValueError("the Triton path requires a CUDA device")
    if not q.is_contiguous() or not x.is_contiguous():
        raise ValueError("the Triton path requires contiguous input")
    if rows not in (32, 64, 128, 256) or k > min(32, rows):
        raise ValueError("choose tile rows 32/64/128/256 and 1 <= k <= min(32, rows)")
    if q.shape[1] > 1024 or len(q) > 65535 or len(x) >= 2**31:
        raise ValueError("prototype limits: D <= 1024, B <= 65535, N < 2^31")
    tiles = triton.cdiv(len(x), rows)
    scores = torch.empty((len(q), tiles * k), device=q.device, dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.int32)
    with torch.cuda.device(q.device):
        _score_tile_and_select[(tiles, len(q))](
            q, x, scores, ids, len(x), q.shape[1], rows,
            triton.next_power_of_2(q.shape[1]), k, tiles, num_warps=4,
        )
    top, order = scores.topk(k, dim=1, sorted=True)
    return Result(top, ids.gather(1, order).to(torch.int64))

