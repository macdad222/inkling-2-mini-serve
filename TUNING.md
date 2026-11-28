# Tuning notes & open experiments

## How to read speed claims (important)

Two different metrics get posted under the same "tok/s" label:

- **Single-stream decode** — one request, steady state. What interactive agents feel. Our number: **~280 tok/s** on 2× RTX 5090.
- **Aggregate at concurrency** — total tokens/sec across N parallel requests. What batch serving feels like.

Known public numbers, by metric:

| Source | Metric | Number | Hardware |
|---|---|---|---|
| This repo | single-stream decode (mixed agentic, long ctx) | ~280 tok/s | 2× RTX 5090, vLLM nightly, NVFP4, DSpark-7 |
| [@coldniko / Strata](https://x.com/coldniko/status/2126649169276174602) | single-stream, structured output | 440.3 tok/s | 1× RTX 5090, SQ-20 quant |
| [@coldniko / Strata](https://x.com/coldniko/status/2126649169276174602) | single-stream, code | 361.9 tok/s | 1× RTX 5090, SQ-20 quant |
| [@coldniko / Strata](https://x.com/coldniko/status/2126649169276174602) | single-stream, structured | 411.8 tok/s | 1× RTX Pro 6000 96GB |
| [@coldniko / Strata](https://x.com/coldniko/status/2126649169276174602) | aggregate @ 64 concurrent | 2,270 / 2,508 tok/s | RTX 5090 / RTX Pro 6000 |
| [@coldniko / Strata](https://x.com/coldniko/status/2126649169276174602) | 60K prompt processing | 19,654 tok/s | 1× RTX 5090 |
| vLLM reference points (measured by third parties) | single-stream | 158–190 tok/s | 1× RTX 5090 / RTX Pro 6000 (Runpod, Petronella, HF hill-climb) |
| [@exolabs](https://x.com/exolabs) | single-stream decode | 210 tok/s | M5 Ultra 96GB (EXO engine) |
| [@exolabs](https://x.com/exolabs) | single-stream decode | 125 tok/s | M5 Max 48GB |
| [@Alexintosh](https://x.com/Alexintosh) | aggregate (assumed) | 1,504.3 tok/s | not stated |

## Strata (@coldniko) — what we verified (2026-11-28)

From the [engine's benchmark infographic](https://x.com/coldniko/status/2126649169276174602) and its [repo](https://github.com/Niko1221/Strata) (MIT, llama.cpp-lineage custom CUDA/HIP/SYCL engine):

- 440.3 tok/s single-stream structured output on one RTX 5090 (575W); 361.9 code; 19,654 tok/s reading a 60K prompt. RTX Pro 6000 96GB: 411.8 structured / 356.9 code.
- Claims "faster than llama.cpp & SGLang and vLLM" for Inkling 2 Mini. Against measured vLLM single-stream on the same card class (~158–190 tok/s), that's a ~2.3–2.8× gap if it holds.
- Their quant: SQ-20 pack = 19.37 GB — roughly the same size as the native NVFP4 checkpoint (~18.8 GB), so the speed edge is the engine (fused loop-arch kernels), not a smaller quant. "Lossless" is their label.
- Caveats before treating 440 as directly comparable to our 280: workload differs (structured output maximizes draft acceptance — "up to 3000 depending on work"), the context length and thinking mode of the single-stream bench are unpublished, and their own benchmark protocol is explicitly still a draft.
- No 262k fp8-KV production story: SQ-20 leaves ~4 GB of KV headroom on a 24 GB card — fine for 60K prompts, not 262k agentic serving on one card.

Compare like with like.

## Our measured baseline (dual RTX 5090, vLLM nightly)

From live `/metrics` over 39,699 verify steps of mixed agentic traffic:

- DSpark-7 draft, probabilistic sampling
- **3.87 accepted tokens per verify step** (average)
- Per-position acceptance: 0.84 / 0.70 / 0.60 / 0.52 / 0.46 / 0.40 / 0.35

Reproduce with `scripts/measure_acceptance.py`.

## A/B queue (ordered by expected value)

1. **`num_speculative_tokens` 7 → 9.** The tail positions still accept 35–40%, well above the ~1/(k+1) break-even for batch≈1 decode. Cost: a little more KV headroom (the 7 was partly chosen to make 262k ctx fit — verify pool headroom first).
2. **`--enable-expert-parallel` vs TP=2.** Consumer boards have no NVLink, so tensor parallelism pays a PCIe all-reduce at every layer boundary — and this model runs **36 effective layer-passes per token** (24 layers, middle 12 looped ×3). Expert parallel keeps MoE experts whole and avoids most per-layer reductions. Unknown whether vLLM's EP path is mature for the looped arch; measure, don't assume.
3. **DFlash2 draft model** — `incoai/Inkling-2-Mini-DFlash2` (~1GB on HF) exists and is what the TensorFold DGX-Spark recipe uses. Community data point: DFlash-2 acceptance on code improved **3.41 → 4.13 tok/verify** with a "LoopCD-Hidden" patch (@onloglogn, ~90 lines, 0% latency overhead). Our DSpark-7 sits at 3.87 on mixed traffic — same league, so a LoopCD-style improvement would be worth ~+10%. Check whether the running vLLM nightly supports `method:"dflash"` before queueing the A/B.
4. **`--enable-async-scheduling`** if present in the current nightly — cheap overlap win for tool-calling agents.
5. **`--max-num-batched-tokens` 4096 → 8192** — prefill throughput for large agentic prompts. Risky at `0.97` utilization with 262k ctx; the current trio (fp8 KV + 0.97 + 4096 + 32 seqs) is what made 262k fit. Only touch with the KV floor in mind.
6. **Benchmark Strata on identical hardware** — headless server on one 5090 (or layer-split across both), SQ-20 pack. Quantifies the custom-kernel gap vs vLLM on the same silicon. Userspace install, separate port, no sudo; does not touch the vLLM production container.

## Context on the looped architecture

- 26B total / 5.4B active MoE; 24 layers, middle 12 loop 3× per token.
- The KV pool has a hard ~15GiB floor on this architecture — long-context fitting is dominated by that, not by weights.
- Community engines multiplying fast: TensorFold (DGX Spark, DFlash2), inky / rustling (Apple silicon), Unsloth Desktop (~1.9× llama.cpp). None of them beat a 2×5090 vLLM stack on single-stream decode as of this writing.
