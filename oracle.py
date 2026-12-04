"""Independent NumPy exact search, usable as a CPU oracle without PyTorch."""
import numpy as np


def exact_numpy(queries, database, k, tile=8192):
    queries = np.asarray(queries, dtype=np.float64)
    database = np.asarray(database, dtype=np.float64)
    if (queries.ndim != 2 or database.ndim != 2 or
            not all(queries.shape) or not all(database.shape)):
        raise ValueError("require nonempty matrices")
    if queries.shape[1] != database.shape[1] or not 1 <= k <= len(database) or tile < 1:
        raise ValueError("dimension mismatch, invalid k, or invalid tile")
    def norm(x):
        size = np.linalg.norm(x, axis=-1, keepdims=True)
        if np.any(size <= 0) or not np.isfinite(size).all():
            raise ValueError("invalid embedding norm")
        return x / size
    queries = norm(queries)
    database = norm(database)
    scores = np.empty((len(queries), 0), dtype=np.float64)
    ids = np.empty((len(queries), 0), dtype=np.int64)
    for start in range(0, len(database), tile):
        next_scores = queries @ database[start:start + tile].T
        next_ids = np.arange(start, start + next_scores.shape[1])
        scores = np.concatenate((scores, next_scores), axis=1)
        ids = np.concatenate((ids, np.broadcast_to(next_ids, next_scores.shape)), axis=1)
        order = np.lexsort((ids, -scores), axis=1)[:, :k]
        scores = np.take_along_axis(scores, order, axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
    return scores, ids

