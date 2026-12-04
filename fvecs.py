"""Read the public SIFT1M .fvecs format without loading the full file into Python."""
from pathlib import Path

import numpy as np


def load_fvecs(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header = handle.read(4)
    if len(header) != 4:
        raise ValueError(f"{path}: missing dimension header")
    dim = int.from_bytes(header, "little", signed=True)
    row_bytes = 4 * (dim + 1)
    if not 1 <= dim <= 65536 or path.stat().st_size % row_bytes:
        raise ValueError(f"{path}: invalid dimension or trailing partial row")
    vectors = np.memmap(path, mode="r", dtype="<i4").reshape(-1, dim + 1)
    if (vectors[:, 0] != dim).any():
        raise ValueError(f"{path}: inconsistent row dimensions")
    return vectors[:, 1:].view("<f4")

