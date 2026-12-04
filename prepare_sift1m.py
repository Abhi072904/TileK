"""Fetch the public ANN-Benchmarks SIFT1M data and export float32 arrays."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
import h5py
import numpy as np

SOURCE = "https://ann-benchmarks.com/sift-128-euclidean.hdf5"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("data"))
args = parser.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)
hdf = out / "sift1m-source.hdf5"
if not hdf.exists():
    part = hdf.with_suffix(".part")
    with urllib.request.urlopen(SOURCE, timeout=60) as source, part.open("wb") as dst:
        shutil.copyfileobj(source, dst, length=1024**2)
    part.replace(hdf)
with hdf.open("rb") as src:
    digest = hashlib.file_digest(src, "sha256").hexdigest()
with h5py.File(hdf, "r") as data:
    for key, name, shape in (("train", "sift-base.npy", (1_000_000, 128)), ("test", "sift-query.npy", (10_000, 128))):
        matrix = data[key]
        assert matrix.shape == shape, (key, matrix.shape)
        buf = np.lib.format.open_memmap(out / name, mode="w+", dtype=np.float32, shape=shape)
        for start in range(0, len(buf), 32768):
            buf[start:start + 32768] = matrix[start:start + 32768]
        del buf
(out / "sift1m-source.json").write_text(json.dumps({"source": SOURCE, "sha256": digest}, indent=2) + "\n")
