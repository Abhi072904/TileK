# Verification status

- CPU, PyTorch 2.15.0+cpu: seven unit tests passed; the CUDA runtime test was skipped because this environment has no NVIDIA GPU. The attached CPU smoke run covers 4,097 synthetic vectors, dimension 37, batches 1/8/32, and dense vs. blocked PyTorch. All six rows matched the reference IDs; the largest score difference was 5.96e-8. CPU times are local smoke measurements, not comparative GPU results.
- Triton 3.9.0 CPU interpreter: the fused selection kernel plus merge produced 100% ID agreement against dense PyTorch for (N, D, B, K, tile) of (11, 19, 3, 11, 32), (129, 37, 5, 8, 64), and (257, 128, 2, 10, 128). These cover partial tiles, K greater than the final tile's population, and non-power-of-two dimensions.
- Triton 3.9.0 offline CUDA compile: default 128-dimensional, 128-row, k=10 configuration built binaries for SM80 and SM90. The binaries are not bundled and were not executed on GPUs.
- Not yet verified: live GPU launch, public SIFT1M benchmark, real GPU latency, allocated VRAM, or throughput.

## Live GPU result (December 2026)

- NVIDIA Tesla T4 (compute capability 7.5), driver 580.82.07, Python 3.12.13, PyTorch 2.6.0+cu124, Triton 3.2.0.
- All eight tests passed after computing ID recall from integer match counts; no tolerance was loosened.
- Both synthetic GPU benchmarks completed. Results are in `benchmarks/`; every checked neighbor matched.
- Public SIFT1M completed on the same T4; all checked cosine neighbor IDs matched the dense comparator.
