# TileK, without the GPU jargon

Imagine searching a million photos for the 10 that look most like one photo you picked. A simple way is to give every photo a similarity score, save all million scores, and then sort out the best 10.

TileK still compares every photo. It works in groups instead. Each group gives back just its 10 best matches, and TileK finds the overall top 10 from that much shorter list. A photo that didn't make its own group's top 10 can't make the overall top 10, because at least 10 photos already beat it in that group.

The real benchmark used a million numerical descriptions of image features, not photos directly. On an NVIDIA T4, TileK got the same answers as PyTorch for every query we checked. Here are the single-query results:

- **Dense PyTorch:** 3.80 milliseconds and 3.93 MiB of extra GPU memory.
- **TileK:** 3.33 milliseconds and 0.64 MiB of extra GPU memory.

Think of extra memory as scratch paper used during the search. Neither figure includes storing the million descriptions themselves. At 32 requests at a time, TileK still used less scratch paper, but was about 13 times slower. The simple takeaway: saving memory and saving time aren't always the same thing.

This is a learning project. Exact GPU search already exists in libraries like Faiss and NVIDIA cuVS. The next useful comparison is against one of those tools on the same GPU.

[Technical write-up](README.md) · [Latency chart](figures/latency.png) · [Memory chart](figures/memory.png) · [Raw SIFT1M results](benchmarks/sift1m-cosine-cuda.json)
