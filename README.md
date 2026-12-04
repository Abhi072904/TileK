# TileK | Exact GPU vector search

[Plain-English walkthrough](PLAIN_ENGLISH.md) · [Raw measurements](benchmarks/) · [Verification record](VERIFICATION.md)

TileK finds the ten closest vectors by cosine similarity. It scans the entire database, but instead of storing every score, a Triton kernel keeps only each tile's top candidates. PyTorch merges the candidates into the final top ten. This is exact search, not an approximate index.

## What the GPU run showed

On one NVIDIA T4 and one million **synthetic Gaussian** vectors, TileK matched the dense PyTorch neighbor IDs on every checked query. It reduced extra GPU allocation compared with dense PyTorch at all three batch sizes, and was faster only at batch size 1.

| Queries per batch | Dense p50 (ms) | TileK p50 (ms) | Dense extra memory (MiB) | TileK extra memory (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 3.717 | **3.371** | 3.934 | **0.640** |
| 8 | **4.785** | 25.852 | 30.769 | **4.886** |
| 32 | **7.663** | 103.792 | 123.062 | **19.209** |

**The tradeoff:** For one query, TileK had 9.3% lower median latency and 83.7% lower additional allocation than the dense baseline. At batch size 32 it still used 84.4% less extra memory, but took 13.5× as long. The blocked PyTorch baseline used even less additional memory. The current Triton design processes each query independently; dense matrix multiplication can reuse the database across a batch. That is a hypothesis for why the gap widens, not a profiler result.

![Median GPU latency by query batch size](figures/latency.png)

![Peak additional GPU allocation by query batch size](figures/memory.png)

## Reproduce it

Run on Linux with a CUDA-capable NVIDIA GPU, Python, NumPy, PyTorch, and a compatible Triton release. The measured runtime used Python 3.12.13, PyTorch 2.6.0+cu124, and Triton 3.2.0.

```sh
python -m unittest discover -v
python bench.py --device cuda --n 1000000 --dim 128 --k 10 \
  --batch-sizes 1 8 32 --tile-rows 128 --warmup 5 --repeats 20 \
  --methods dense blocked triton --json benchmarks/million-synthetic-cuda.json
python plot_benchmarks.py
```

Benchmarks used FP32 cosine similarity and one seed. Latency is synchronized wall time per batch, excluding normalization, input loading and warmup. Memory means additional PyTorch-allocated GPU memory above a resident-input baseline, not total device memory. For batch sizes 1, 8 and 32 respectively, the checker compared 1, 8 and 16 queries against the dense reference. The CUDA tests also cover partial tiles and non-power-of-two dimensions.

Raw files: [small synthetic](benchmarks/small-cuda.json) · [million synthetic](benchmarks/million-synthetic-cuda.json). [Original experiment notes](EXPERIMENT.md).

## Public SIFT1M: the same tradeoff held

On one million real image descriptors from [ANN-Benchmarks SIFT1M](https://github.com/erikbern/ann-benchmarks#data-sets), TileK matched every checked cosine neighbor ID. The reference was dense PyTorch cosine search, not the dataset's supplied Euclidean labels.

| Queries per batch | Dense p50 (ms) | TileK p50 (ms) | Dense extra memory (MiB) | TileK extra memory (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 3.803 | **3.332** | 3.934 | **0.640** |
| 8 | **4.884** | 25.387 | 30.769 | **4.886** |
| 32 | **7.861** | 103.652 | 123.062 | **19.209** |

At batch size 1, TileK was **12.4% faster by median latency** and used **83.7% less additional allocated GPU memory** than dense PyTorch. At batch size 32 it was 13.2× slower. These are measurements from one T4 session, not general speedup claims. See the [public benchmark JSON](benchmarks/sift1m-cosine-cuda.json) for all three backends, p95 latency, and the dataset SHA-256.

```sh
python -m pip install h5py
python prepare_sift1m.py
python bench.py --device cuda --database data/sift-base.npy --queries data/sift-query.npy \
  --n 1000000 --dim 128 --k 10 --tile-rows 128 --batch-sizes 1 8 32 \
  --warmup 5 --repeats 20 --methods dense blocked triton --json benchmarks/sift1m-cosine-cuda.json
```

## How this compares with prior work

[Faiss's 2017 GPU similarity-search paper](https://arxiv.org/abs/1702.08734) describes optimized GPU k-selection for exact and approximate search. [NVIDIA cuVS](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/brute-force) also provides exact brute-force search. TileK is an implementation and measurement exercise, not a new search algorithm or a production benchmark against either library.

Next experiments: compare against Faiss GPU or cuVS with matching metric, precision and batch sizes; repeat timings across independent runs; profile candidate selection and merge; then test reusing database tiles across several queries. No profiler results or optimized-library comparison are claimed yet.
