# kiln
A small LLM inference engine in Rust with handwritten CUDA kernels, built to learn and measure GPU performance.

## Benchmarks

2048 × 2048 float matmul on a Tesla T4 (Colab), median of 20 runs.

| Version      | Median time | GFLOPS | Speed-up |
|--------------|-------------|--------|----------|
| Naive        | 0.0355 s    | 484    | 1.0×     |
| 16 × 16 tile | 0.0208 s    | 826    | 1.7×     |
| 32 × 32 tile | 0.0167 s    | ~1,030 | 2.1×     |
| 32 × 32 tile, 2 × 2 patch | 0.0100 s | ~1,720 | 3.6× |

A 4 × 4 patch showed no clear gain over 2 × 2 (middle of three runs: ~1,560 GFLOPS).

### Matrix × vector, 8192 × 8192

Tesla T4 (Colab), median of 20 runs, all weights equal.

| Version            | f32      | int8     |
|--------------------|----------|----------|
| One thread per row | 4.327 ms | 4.320 ms |
| One block per row  | 1.041 ms | 0.358 ms |

int8 only helped once memory traffic became the limit.

### Quantization, random weights

| f32      | int8     | Relative error | Speed-up |
|----------|----------|----------------|----------|
| 1.043 ms | 0.379 ms | 0.399%         | 2.75×    |

Outlier test: setting one weight to 100.0 raised the error to 36.4%, because the single scale stretched to fit it and the other weights rounded to just -1, 0 or 1.

Per-row scales brought the outlier test down from 36.4% to 1.064% error (f32 1.022 ms, int8 0.372 ms), because the outlier now only affects its own row.

### Real weights: SmolLM2-135M

`model.layers.0.mlp.gate_proj.weight` (1536 × 576), made-up input, Tesla T4, median of 20 runs.

| f32      | int8 (per-row) | Relative error |
|----------|----------------|----------------|
| 0.037 ms | 0.037 ms       | 0.815%         |

## Model pieces

- RMSNorm: checked against a CPU version with real SmolLM2-135M weights and made-up input. Largest difference 0.00000012 (largest output 0.4251).
- RoPE: checked against a CPU version of the same formula (128 tokens, 9 heads, 64 numbers each). Largest difference 0.00001057.
- Causal attention: checked against a CPU version (300 tokens, 9 heads, 3 KV heads, made-up input). Largest difference 0.00000009. No KV cache yet.
- Feed-forward block: checked against a CPU version with real SmolLM2-135M weights (8 tokens, 576 → 1536 → 576, made-up input). Largest difference 0.00042725 (largest output 340.0623).
- Full layer 0: matches PyTorch on real SmolLM2-135M weights (16 tokens, made-up input). Largest difference 0.00000525 (largest output 12.4255).
- Full model (30 layers): same next token as PyTorch (260) for 8 made-up token ids. Largest score difference 0.000025 (largest score 20.3306).
- Text generation (greedy, no KV cache yet): 40 tokens in 1.90 s, 21.1 tokens/s on a Tesla T4 (single run).
- KV cache: same text, 40 tokens in 0.26 s, 152.8 tokens/s (single run), 7.2× faster than without it.
- llama.cpp baseline (commit d175e9b, f32, same model, Tesla T4): 263.58 ± 27.78 tokens/s generation (llama-bench tg40, 5 repeats).
- Kiln with the same generation-only timing: 156.1 tokens/s (single run, 39 tokens), about 59% of llama.cpp.
- Profile (39 tokens, syncing after each step): feed-forward 36.4%, q/k/v/o projections 23.0%, word scoring 8.6%, RMSNorm 8.3%, attention 5.4%.
- Faster linear kernel (32 threads per output, warp shuffle): same text, 178.5 tokens/s (single run), up from 156.1, about 68% of llama.cpp.
- No zero-filling of output buffers: same text, 197.4 tokens/s (single run), about 75% of llama.cpp.
- Second profile: even tiny steps cost about 9-12 µs per kernel (add, cache append, RoPE), which suggests launch and wait overhead matters a lot. There are about 17 kernel launches per layer.
- Merged gate, up and SiLU into one kernel: same text, 244.6 tokens/s (single run), up from 197.4, about 93% of llama.cpp.
- Fused residual add with the next RMSNorm: no measurable gain. Same-session A/B, five runs each: median 276.7 tokens/s before (242.7 to 280.1) and 252.2 after (242.4 to 286.6). Runs swing between about 245 and 285 tokens/s, more than the effect being measured, so the earlier jump from 244.6 was not due to this change.
- Optional int8 weights (`KILN_INT8=1`, per-row scales): median 405.6 tokens/s against 246.1 for f32 over five alternating runs each (271.6 to 410.2, and 230.3 to 285.9), about 1.65×. On the 8-token check the next token still matches PyTorch (260), but the largest score difference rises to 0.601 (largest score 20.33), from 0.000025 with f32. The generated text differs from f32. Not comparable with the llama.cpp figure, which is f32.
- int8 accuracy on 323 tokens of `eval.txt`, same input to every version: full int8 picks the same next token as f32 310/323 times (96.0%), loss 2.7695 against 2.7633. Keeping word scoring in f32 gives 313/323 (96.9%), loss 2.7662. One small text, so a first estimate.
- int8 profile (39 tokens, syncing after each step): q/k/v/o projections 26.1%, feed-forward 20.2%, RoPE 11.0%, attention 9.1%, cache append 8.6%, RMSNorm 7.7%, add + RMSNorm 7.1%, add 5.1%, word scoring 3.7%, CPU copies 1.5%. The profiled run was 133.7 tokens/s, so syncing itself is a large part of these times.
- Allocate and free, idle GPU: 2.42 µs for 576 floats, 1.75 µs for 1536.
- Buffer reuse (int8, same text): faster in all five alternating pairs. Median 457.8 tokens/s with the pool against 318.2 without (`KILN_NO_POOL=1`), but runs vary widely (272.2 to 462.0 and 262.7 to 395.5). The faster runs suggest about 459 against 392, roughly 0.37 ms saved per token.
- CPU queuing vs GPU wait (int8 with pool, eight runs, 2 CPU cores): queuing the 30 layers took 1.17 to 1.25 ms per token in seven runs (1.74 in one). The wait after queuing ranged from 0.56 to 2.29 ms, and whole-token time from 2.20 to 3.99 ms mostly followed it. So the run-to-run swing is mainly on the GPU side of this split, not in CPU queuing. Cause not yet known.
- GPU clock log (six runs): slower runs had lower SM clocks (about 630 to 810 MHz at 3.84 ms per token, 1590 MHz at 2.21 ms), while the memory clock stayed at 5000 MHz. This points to SM clock ramp-up as the main cause of the swings, and suggests int8 decoding now depends on more than memory bandwidth.
- Prompt-lookup speculative decoding (int8, 4 guesses, 199 timed tokens, single runs, after a warm-up run): same text as without it. "The capital of France is": 787.0 tokens/s against 433.8, 150/165 guesses accepted, 50 passes instead of 200. Lighthouse prompt: 688.4 against 429.2, 132/184 accepted, 68 passes. Both outputs fall into repetition, which flatters the method.
- Same, shorter run on "Water boils at one hundred degrees" (29 timed tokens): 12/14 guesses accepted, 18 passes instead of 30. Timed at 424.2 against 275.0 tokens/s, but the window is about 0.1 s and the baseline looks slow from clock variation, so trust the pass count more than the speed ratio.
- Fused q, k and v into one kernel (int8, no drafting, 199 timed tokens, eight alternating runs each): median 457.5 tokens/s against 431.2 before, about 6% faster, or 0.13 ms per token for 60 fewer launches. Same opening text. Longer timed runs with a warm-up were much steadier than the earlier 39-token runs.
- Fused RoPE and the KV cache writes into one kernel (same setup): median 489.8 tokens/s against 456.4, about 7% faster, or 0.15 ms per token for 90 fewer launches. Output with drafting is identical before and after.
- CUDA graph test (270 tiny kernels, three runs): separate launches took 0.60 to 0.61 ms to queue and 0.60 to 0.68 ms in total. One graph replay took 0.10 to 0.11 ms to queue and 0.34 to 0.35 ms in total. Not yet built into the engine.
- Step toward graphs (own stream, token position read from GPU memory): same drafted output, and no meaningful speed change (median 497.1 tokens/s against 495.9 before, four alternating runs each).
- Graph replay for single-token passes (int8, no drafting, five alternating runs each): 199 of 200 passes replayed, same text with and without drafting, but no speed gain (median 492.3 tokens/s with the graph, 492.4 without). The likely reason is that the GPU, not launching, is now the limit.
- CUDA event profile (int8, no drafting, 199 tokens): feed-forward 29.3%, q/k/v/o projections 18.2%, attention 17.7%, RMSNorm 7.2%, add + RMSNorm 7.0%, word scoring 7.0%, RoPE + cache 5.6%, add 4.5%, CPU copies 3.6%. The markers slowed the run from 498.4 to 314.4 tokens/s, so use this as a ranking, not as exact times.
- int8 kernels load four weights and inputs at a time (`char4`, `float4`): median 535.0 tokens/s against 493.2 before over six alternating runs each, about 8% faster. Accuracy on `eval.txt` is unchanged (310/323, loss 2.7695).
- Attention loads q and k four values at a time (`float4`), int8, no drafting, five alternating runs each: median 569.5 tokens/s against 532.7 over 199 tokens (about 7% faster), and 458.6 against 393.4 over 799 tokens (about 17% faster). Same text on the lighthouse prompt.
- Splitting attention's value mixing across all 256 threads: same text over 799 tokens on three prompts, but no clear gain (median 565.5 tokens/s against 560.2 at 199 tokens, 457.4 against 447.4 at 799, both within run-to-run spread). Reverted to keep the simpler kernel.
- Why long contexts are slower (CUDA event profile, ms per token at 200 and 800 tokens): attention 0.357 to 0.810, RMSNorm 0.181 to 0.263, q/k/v/o projections 0.445 to 0.523, all steps together 2.484 to 3.162. Attention accounts for about two thirds of the growth. Times include marker overhead.


