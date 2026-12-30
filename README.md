# kiln
A small LLM inference engine in Rust with handwritten CUDA kernels, built to learn and measure GPU performance.

## Benchmarks

2048 × 2048 float matmul on a Tesla T4 (Colab), median of 20 runs.

| Version      | Median time | GFLOPS | Speed-up |
|--------------|-------------|--------|----------|
| Naive        | 0.0355 s    | 484    | 1.0×     |
| 16 × 16 tile | 0.0208 s    | 826    | 1.7×     |
| 32 × 32 tile | 0.0167 s    | ~1,030 | 2.1×     |
