# TileK: exact GPU embedding search

First milestone for a one-million-vector NVIDIA portfolio project. **Question:** Can we avoid writing the entire cosine-score matrix, and what does that buy or cost compared with a good PyTorch baseline? This searches every vector; it is not approximate nearest-neighbor search or a vector database.

| Backend | Work completed | Score data written to global memory |
| --- | --- | --- |
| `dense` | PyTorch matrix multiplication + top-k reference | B × N scores |
| `blocked` | PyTorch chunks + running exact candidate merge | B × chunk peak score shape; all N scores are computed and written over the run |
| `triton` | One program per (query, database tile): FP32 similarity and tile-local top-k; PyTorch final merge | B × ceil(N / tile) × k scores and the same number of int32 IDs; no B × N score matrix |

B is query batch size; N is database rows. Every global top-k candidate must be in its tile's top k. The Triton prototype writes those candidates and merges them on the GPU using PyTorch. Its first design deliberately favors simplicity: single-query tiles, FP32 vector reductions, and repeated max selection rather than Tensor Cores or bitonic selection. It may lose to vendor GEMM, especially at higher batch sizes. This is a hypothesis to test, **not a performance claim**.

## Run a smoke check

Use Python 3.10+, NumPy and PyTorch. Choose a wheel using [PyTorch's install guide](https://pytorch.org/get-started/locally/). For the experimental path, use Linux, an NVIDIA CUDA GPU, and a compatible [Triton release](https://triton-lang.org/main/getting-started/installation.html) (prefer the version paired with your PyTorch installation). Start here:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
# Install PyTorch per the guide for the machine's CPU/CUDA setup.
python -m unittest discover -v
python bench.py --device cpu --n 4096 --batch-sizes 1 8 32 --repeats 20 --methods dense blocked
```

Without PyTorch, the four NumPy/reader tests still run; PyTorch tests explicitly skip. With an NVIDIA GPU, run the same tests to check the Triton backend before benchmarking. Inputs are normalized before timing; cosine scores and candidate IDs are checked against dense FP32 PyTorch on the verification subset. Equal scores at a cutoff may return different valid IDs; compare scores within tolerance and inspect the reported ID recall separately. PyTorch's score comparisons do not cover architectures or tasks that have not been run.

## The million-vector experiment

1. Start with a small synthetic CUDA run for compilation and sanity checking:
   ```sh
   python bench.py --device cuda --n 4097 --dim 128 --batch-sizes 1 8 32 --repeats 20 --json small-cuda.json
   ```
2. Download and extract **ANN_SIFT1M** from the [original TexMex corpus](http://corpus-texmex.irisa.fr/) if available, or use the [TensorFlow Datasets SIFT1M catalog](https://www.tensorflow.org/datasets/catalog/sift1m) and export train/test embedding matrices as float32 .npy files. Record the source and data hashes; do not commit dataset files. This project reranks with **cosine**, so use its PyTorch reference rather than the dataset's provided Euclidean results.
   ```sh
   python bench.py --device cuda --database data/sift_base.fvecs \
     --queries data/sift_query.fvecs --n 1000000 --dim 128 \
     --batch-sizes 1 8 32 128 --k 10 --tile-rows 128 --warmup 10 \
     --repeats 50 --json sift1m-results.json
   ```
   A 128-query dense score matrix for 1M rows needs about 488 MiB before workspace and other allocations. If out of memory, lower the batch sizes, report the OOM, and still benchmark the blocked and Triton paths at large batch sizes with `--methods blocked triton`. The reference remains capped at `--verify-batch` queries.
3. Repeat with tiles 64, 128 and 256, and vary PyTorch chunk size as well. Compare p50/p95 latency, throughput, and peak incremental PyTorch-allocated GPU memory on the same hardware. Record GPU, driver, CUDA/torch/Triton versions, clocks, inputs, commit, repeated-run variance, and out-of-memory conditions; the JSON captures configuration and most software metadata. CLI latency is synchronized wall time, including dispatch/allocations, excluding compilation warm-up, input loading, and normalization. The allocator measure includes tensors allocated via PyTorch and does not represent all driver or non-PyTorch allocations. CPU memory fields are null.
4. Capture one representative trace with the [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html):
   ```sh
   nsys profile --trace=cuda,nvtx -o tilek-profile \
     python bench.py --device cuda --n 100000 --batch-sizes 1 32 --warmup 3 --repeats 5
   ```
   Inspect NVTX regions labeled `search/<backend>/b<batch>`. Use the trace to pick one bottleneck to optimize next. Try replacing repeated selection with a faster top-k routine, or batching queries around tiled matmul, then rerun identical correctness and performance checks.

**Portfolio finish line:** a reproducible repo with correctness results, a one-page before/after graph, and an explanation of when the custom kernel loses as well as when it wins. No production claims, fabricated results, or NVIDIA affiliation.

