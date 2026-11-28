# Tuning notes & open experiments

## How to read speed claims (important)

Two different metrics get posted under the same "tok/s" label:

- **Single-stream decode** — one request, steady state. What interactive agents feel. Our number: **~280 tok/s** on 2× RTX 5090.
- **Aggregate at concurrency** — total tokens/sec across N parallel requests. What batch serving feels like.

Known public numbers, by metric:

| Source | Metric | Number | Hardware |
|---|---|---|---|
| This repo | single-stream decode | ~280 tok/s | 2× RTX 5090, vLLM nightly, NVFP4, DSpark-7 |
| [@exolabs](https://x.com/exolabs) | single-stream decode | 210 tok/s | M5 Ultra 96GB (EXO engine) |
| [@exolabs](https://x.com/exolabs) | single-stream decode | 125 tok/s | M5 Max 48GB |
| [@coldniko](https://x.com/coldniko/status/2126649169276174602) | aggregate @ 64 concurrent | up to 3,000 tok/s | NVIDIA ("Strata" engine, recipe unpublished at time of writing) |
| [@coldniko](https://x.com/coldniko/status/2126649169276174602) | prompt processing | up to 22,000 tok/s | same |
| [@Alexintosh](https://x.com/Alexintosh) | aggregate (assumed) | 1,504.3 tok/s | not stated |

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

## Context on the looped architecture

- 26B total / 5.4B active MoE; 24 layers, middle 12 loop 3× per token.
- The KV pool has a hard ~15GiB floor on this architecture — long-context fitting is dominated by that, not by weights.
- Community engines multiplying fast: TensorFold (DGX Spark, DFlash2), inky / rustling (Apple silicon), Unsloth Desktop (~1.9× llama.cpp). None of them beat a 2×5090 vLLM stack on single-stream decode as of this writing.
