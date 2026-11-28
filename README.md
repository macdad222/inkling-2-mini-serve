# Inkling 2 Mini on consumer GPUs — vLLM serving recipe

A production-tested recipe for serving [Thinking Machines' Inkling 2 Mini](https://thinkingmachines.ai) (looped 26B MoE, 5.4B active parameters) on consumer/workstation NVIDIA GPUs with vLLM, including a script to measure speculative-decode acceptance from live server metrics.

## Results (dual RTX 5090, measured in production serving)

| Metric | Value |
|---|---|
| Steady-state decode | ~280 tok/s |
| Max context | 262,144 tokens |
| DSpark-7 acceptance | 3.87 tokens per verify step |
| Acceptance by draft position | 0.84 / 0.70 / 0.60 / 0.52 / 0.46 / 0.40 / 0.35 |

For comparison: @coldniko's Strata (custom CUDA engine) reports 440 tok/s single-stream on one RTX 5090 with its SQ-20 quant (structured-output workload, their bench) and ~2,270 tok/s aggregate at 64 concurrent. The best measured vLLM single-stream elsewhere is ~190 tok/s on an RTX Pro 6000. @exolabs posts 210 tok/s on a 96GB M5 Ultra, 125 tok/s on M5 Max.

## Quick start

```bash
export INKLING_API_TOKEN="pick-something-long"
docker compose up -d
```

Then point an OpenAI-compatible client at `http://<host>:8000/v1`.

## The serve command, flag by flag

The full command lives in [`docker-compose.yml`](docker-compose.yml) with a comment on every flag. The short version of *why* each one matters for this specific model:

- **`--kv-cache-dtype fp8`** — halves KV footprint. This is what makes 262k context fit on 32GB cards alongside weights at `--gpu-memory-utilization 0.97`. On this looped architecture the KV pool has a hard floor of ~15GiB; without fp8 the long context does not fit.
- **`--speculative-config` with DSpark, 7 tokens, probabilistic** — the looped arch does 36 effective layer-passes per token (24 layers, middle 12 looped ×3), so each decode step is expensive relative to a normal 24-layer model. Speculative decoding is where the real speedup lives. Measured: 3.87 accepted tokens per verify step, and the 7th draft position still accepts 35% — above break-even, so longer drafts are worth testing.
- **`--tensor-parallel-size 2`** — splits the model across both GPUs. Caveat: consumer boards have no NVLink, so every layer boundary pays a PCIe all-reduce, ×36 effective passes. We are A/B-testing `--enable-expert-parallel` (MoE experts stay whole; no per-layer all-reduce) — see TUNING.md.
- **`--enable-prefix-caching --enable-chunked-prefill`** — agentic workloads resend large system prompts; prefix caching is a large win, chunked prefill keeps decode interleaved.
- **`--max-num-batched-tokens 4096`** — prefill chunk size, co-tuned with `0.97` memory utilization and 32 max seqs so 262k context fits.
- **`--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice`** — native thinking + tool-call parsing for agent frameworks.

## Measuring your own acceptance rate

The number that matters for spec-decode tuning is accepted tokens per verify step, not raw tok/s. Pull it from the live server:

```bash
python3 scripts/measure_acceptance.py --host http://localhost:8000 --token "$INKLING_API_TOKEN"
```

Prints the lifetime average, per-position acceptance, and whether the tail positions are still above break-even (i.e., whether you should raise or lower `num_speculative_tokens`).

## Tuning notes & open experiments

See [TUNING.md](TUNING.md) for the full list — spec length 7→9 A/B, expert-parallel vs TP=2 on NVLink-less boards, async scheduling, and what the community has reported so far.

## Community context

- [@coldniko](https://x.com/coldniko) — Strata engine: 440 tok/s single-stream on RTX 5090 (SQ-20 quant, structured output), 2,270 tok/s at 64 concurrent — custom loop-arch kernels, currently the fastest public single-stream claim
- [@exolabs](https://x.com/exolabs) — 210 tok/s decode / 3620 tok/s prefill on M5 Ultra, 125 tok/s on M5 Max (EXO engine, macOS)
- [@onloglogn](https://x.com/onloglogn) — LoopCD-Hidden patch lifted DFlash-2 acceptance from 3.41 → 4.13 tok/verify on code tasks
- [@Alexintosh](https://x.com/Alexintosh) — reported 1,504.3 tok/s on Inkling-mini-2 (no recipe published yet)
- [@mhelcig / ISTA-DASLab](https://x.com/mhelcig) — GSQ-RCO 3.5bpw quant (llama.cpp), 99% of base quality on a 12GB GPU

## Requirements

- NVIDIA RTX 5090 / RTX Pro 6000 class GPU(s), 32GB+ VRAM each
- vLLM nightly (`vllm/vllm-openai:nightly` — loop-arch kernels are recent; older builds lack them)
- Docker + NVIDIA Container Toolkit

## License

MIT — see [LICENSE](LICENSE). Not affiliated with Thinking Machines; just sharing what works.
