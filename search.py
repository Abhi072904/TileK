"""Exact cosine top-k over pre-normalized float32 input tensors."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Result:
    scores: torch.Tensor
    indices: torch.Tensor


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Convert once, outside measured search. Reject zero and nonfinite rows."""
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("embeddings must be a nonempty matrix")
    x = x.to(dtype=torch.float32).contiguous()
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if not torch.isfinite(norm).all().item() or (norm <= 0).any().item():
        raise ValueError("embeddings must be finite with nonzero row norms")
    return (x / norm).contiguous()


def validate(q: torch.Tensor, x: torch.Tensor, k: int) -> None:
    if q.ndim != 2 or x.ndim != 2 or not all(q.shape) or not all(x.shape):
        raise ValueError("queries and database must be nonempty matrices")
    if q.shape[1] != x.shape[1]:
        raise ValueError("embedding dimension mismatch")
    if q.device != x.device or q.dtype != torch.float32 or x.dtype != torch.float32:
        raise ValueError("inputs must be float32 and on the same device")
    if not 1 <= k <= x.shape[0]:
        raise ValueError("k must be between 1 and database size")


def dense(q: torch.Tensor, x: torch.Tensor, k: int) -> Result:
    """Materialize all query-by-database scores as the dense reference."""
    validate(q, x, k)
    scores, ids = (q @ x.T).topk(k, dim=1, sorted=True)
    return Result(scores, ids)


def blocked(q: torch.Tensor, x: torch.Tensor, k: int, chunk: int = 8192) -> Result:
    """Bound score scratch to B x chunk; retain only the best k between blocks."""
    validate(q, x, k)
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    best = None
    for start in range(0, x.shape[0], chunk):
        tile = x[start : start + chunk]
        scores, ids = (q @ tile.T).topk(min(k, len(tile)), dim=1, sorted=False)
        ids = ids + start
        if best is not None:
            scores = torch.cat((best.scores, scores), dim=1)
            ids = torch.cat((best.indices, ids), dim=1)
        keep, order = scores.topk(min(k, scores.shape[1]), dim=1, sorted=True)
        best = Result(keep, ids.gather(1, order))
    assert best is not None
    return best


def agreement(q: torch.Tensor, x: torch.Tensor, ref: Result, out: Result,
              atol: float = 3e-6, rtol: float = 1e-5) -> dict:
    """Validate actual scores and ID legality; report recall separately for ties."""
    if out.scores.shape != ref.scores.shape or out.indices.shape != ref.indices.shape:
        raise AssertionError("result shape mismatch")
    ids = out.indices
    if ids.dtype != torch.int64 or (ids < 0).any().item() or (ids >= len(x)).any().item():
        raise AssertionError("result contains invalid database IDs")
    ordered_ids = ids.sort(dim=1).values
    if (ordered_ids[:, 1:] == ordered_ids[:, :-1]).any().item():
        raise AssertionError("result contains repeated database IDs")
    recompute = (q[:, None, :] * x[ids]).sum(dim=-1)
    torch.testing.assert_close(out.scores, recompute, atol=atol, rtol=rtol)
    torch.testing.assert_close(out.scores, ref.scores, atol=atol, rtol=rtol)
    matches = (ids[:, :, None] == ref.indices[:, None, :]).any(dim=2)
    return {
        "ref_id_recall_at_k": matches.sum().item() / matches.numel(),
        "max_abs_score_error": (out.scores - ref.scores).abs().max().item(),
    }

