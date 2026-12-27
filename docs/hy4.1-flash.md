# Hy4.1-flash in TandemEngine

![Hy4.1-flash in TandemEngine v0.26.0 and TandemApp v0.21.0](media/release-v0.26.0-hero.png)

TandemEngine serves [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (`hy_v4_flash` family) on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory) from our standalone EXL3 3.56 bpw pack [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5). The pack is public and needs no Hugging Face token.

## Architecture and changes from Hy4-flash

Hy4.1-flash keeps the ~220B-total / ~11B-active backbone of [Hy4-flash](hy4-flash.md). It has 42 latent-attention layers (30 sliding-window and 12 sparse with a learned indexer), one dense layer, and 41 MoE layers (512 routed experts, top-16 active, plus one shared expert). Four 64B-parameter Engram n-gram tables sit on SSD behind a 2 GiB row cache, and a 27-layer SigLIP2 vision tower handles images. State costs `16,896 B/tok` on the 12 sparse layers.

Compared to Hy4-flash, this checkpoint upgrades the embedded drafter to DFly2.1, changes the Engram storage target, and narrows the chat template to two reasoning modes:

| Component | Hy4-flash (`hy4-3.56`) | Hy4.1-flash (`hy41-3.56`) |
|-|-|-|
| Speculative drafter | Standalone 3-layer `DFly2-B6` (`1.60 GB` separate download, block size 6, 5 drafted tokens) | Embedded 5-layer `DFly2.1` inside the main shards (`block_size = 8`, 7 drafted tokens, zero separate download) |
| DFly feature fusion | `gate` (`fuse01`) plus hidden correction | `fuse012` (`gate`, `gate1`, `gate2`), `sample_from_anchor`, and rank-128 low-rank `logit_correction` with 7 FP32 `slot_scale` factors |
| DFly2.1 CUDA kernels | `Q = 6` split-K Flash-MLA | `Q = 7` split-K Flash-MLA (`hy4_dfly_flash_split_kernel<7, 4, true>`) + packed 5-bit `kv_b_proj` `vdense_xh` + fused `lc_gu` EXL3 path |
| Multi-lane joint verify cap | Up to 40 active rows at 8 lanes (`JOINT_ROWS_AT`) | Up to 48 active rows at 8 lanes (`JOINT_ROWS_AT_D7 = {2:16, 3:24, 4:32, 5:40, 6:42, 7:48, 8:48}`) |
| Engram tables (`40.92 GB`) | `target = "fp8_e4m3_row_round_trip"` | `target = "stored"` (`fp8_done = false`, 5-bit `mul1`, relative Frobenius error `3.18-3.24 %`) |
| Chat template reasoning modes | 3 modes: `no_think`, `high`, `max` | 2 modes: `no_think`, `high` (`tokenizer.py` detects supported modes and maps `xhigh`/`max` to `high`) |
| Vision tower | 27-layer `model.vit.*` (5-bit EXL3, `0.48 GB`, FP32 / TF32 off) | 27-layer SigLIP2 `model.vit.*` (5-bit EXL3, `0.48 GB`, FP32 / TF32 off) |

## Standalone EXL3 3.56 bpw pack and held-out quality

Profile `hy41-3.56` loads [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5) pinned at commit `fbfd275a2d35ede6ee7eec99e8f044f420d9d914`. The pack totals `112.40 GB` across 22 verified files (`71.37 GB` EXL3 trunk/head/DFly2.1/ViT shards, `40.92 GB` Engram tables, `0.11 GB` tokenizer and metadata).

- We converted the pack from `tencent/Hy4.1-flash` (`0db36964`) with balanced 4-domain calibration (`360 x 2,048` rows, `563,786` active tokens across prose, thinking, code, and multi-turn tool calls, `-mae 0.25 -mar 600000`).
- All 41 MoE layers saw zero dead experts (`0 / 20,992` zero-hit experts). Structural auditing verified `1,968 / 1,968` tensors and `62,976` expert projections with zero problems (`quality/audit.json`).
- On the end-of-turn check (`quality/eot.txt`), `<｜hy_end:opensource｜>` is top-1 at `p = 1.0000` on finished turns and `'The'` is top-1 at `p = 0.9998` on open turns.
- Load-time engine checks on DGX Spark GB10 pass `430 / 430` `R83` prompt-order weight checks (`0` failed) and `48 / 48` bit-exact `self_check` rows (`bad = []`, sparse group selection active, sliding-window rings wrapped, 9 groups closed inside verify blocks).

Held-out perplexity across five 16-row sets of 2,048 tokens (`32,752` scored positions per domain, `quality/ppl5_hy41_356.json`):

| Domain | Full-seq PPL | Full top-1 | Assistant-only PPL | Assistant top-1 | Assistant tokens |
|-|-:|-:|-:|-:|-:|
| Prose (`conv2048`) | 8.496 | 63.66 % | 3.377 | 69.80 % | 27,578 |
| Chat (`chat2048`) | 8.249 | 59.19 % | 7.273 | 59.79 % | 32,352 |
| Code (`code2048`) | 13.185 | 63.62 % | 1.681 | 85.74 % | 13,587 |
| Thinking (`think2048`) | 2.293 | 82.76 % | 1.670 | 86.07 % | 30,224 |
| Tool calling (`tools2048`) | 242.089 | 43.26 % | 2.440 | 77.99 % | 6,579 |

## DGX Spark GB10 measurements (2026-12-27)

We measured TandemEngine `0.26.0` live on one NVIDIA DGX Spark (GB10, 128 GB unified memory). The server ran with `--max-len 262144`, `QSE_PARALLEL=8`, `QSE_KV_POOL=on`, `VISION=on`, `QSE_RUNNER_PIPE=1`, `MEM_CEILING_GIB=79`, `MEM_PEAK_GIB=81`, and the embedded 5-layer DFly2.1 plus lookup drafter (`--drafter mtp --k 12`).

![Hy4.1-flash served decode and DFly2.1 scaling on DGX Spark GB10](media/hy41-v0260-speed-benchmarks.png)

### Served single-lane and multi-lane decode

| Workload | Throughput (tok/s) | Notes |
|-|-|-|
| Plain greedy decode (`B=1`, no drafter) | `24.8` | Baseline single-lane reference |
| Code generation (`B=1`, greedy, drafted) | `51.5` | `2.08x` over plain decode |
| Realistic 3.7k technical summary (`B=1`, greedy) | `36.0` median (`39.7` warm) | `2.97 s` cold TTFT (`1,262 tok/s`), 3/3 byte-exact |
| Thinking-on technical summary (`B=1`, `high`) | `38.2` | Clean `<think:opensource>` separation |
| Multi-turn `<think>`-stripped follow-up (`T3`) | `58.2` | `9.5x` TTFT speedup (`97.2 %` prefix reused) |
| Parallel `argkey` tool calls (`B=1`) | `6.80 tok/round` | Clean multi-call schema extraction |
| Concurrent `B=2` (256 tok/lane, 3-run median) | `51.4` E2E (`54.0` decode agg) | CUDA-graphed joint verify + packed DFly2.1 |
| Concurrent `B=4` (256 tok/lane, 3-run median) | `65.0` E2E (`65.9` decode agg) | CUDA-graphed joint verify + packed DFly2.1 |
| Concurrent `B=8` (256 tok/lane, 3-run median) | `93.7` E2E (`97.8` decode agg) | `102.3 tok/s` sustained runner steady over 345 rounds |
| 8-lane heterogeneous mixed waves | `79.8` & `84.0` E2E | Text, thinking, sampled, tools, vision OCR (`16/16` pass) |

CUDA-graphed embedded DFly2.1 (`Q=7`) draft latency stays 0-bit identical across packed batches. Solo runs take `5.41-5.51 ms` (`5.87 ms` packed `B=1`). Packed batches run in `6.02 ms` at `B=2` (`3.01 ms/lane`), `7.20 ms` at `B=4` (`1.80 ms/lane`), and `10.84 ms` at `B=8` (`1.35 ms/lane` across 56 drafted tokens).

### Long-context prefill and cache reuse

![Hy4.1-flash cold prefill scaling to 128k, warm cache reuse, and unified memory budget](media/hy41-v0260-long-context-memory.png)

| Context length | Cold prefill rate | Warm follow-up TTFT | Speedup | Needle-in-a-haystack |
|-|-|-|-|-|
| `2.8k` tokens | `1,245 tok/s` | - | - | Exact |
| `16k` tokens | `1,342 tok/s` | - | - | Exact |
| `35.7k` tokens | `1,354 tok/s` | `0.25 s` | `105x` | Exact |
| `66k` tokens | `1,330 tok/s` | `0.21 s` | `238x` | Exact |
| `127.1k` tokens | `1,307 tok/s` | `0.23 s` | `416x` | Exact |

Cold prefill holds within `3.5 %` from `16k` through `127.1k` tokens. Every embedded needle returned verbatim.

The 27-layer SigLIP2 vision tower (`0.48 GB` at 5-bit EXL3) runs in FP32 with TF32 off. Solo TTFT is `0.65-0.85 s` on `768x256` and `800x450` inputs (`2.62 s` on `1600x900`). Concurrent vision waves beside 7 active text lanes returned exact OCR and color-shape answers.

With 8 lanes on the 262k paged KV pool, weights take `68.4 GiB` and load reaches `71.27 GiB` allocated (`71.87 GiB` reserved) in `57.6-73.3 s`. After 72 live stress requests up to `127.1k` (`5,497` rounds), allocation settled at `72.38 GiB` (`73.35 GiB` reserved, `75.54 GiB` peak) with `0.0 GiB` over-peak, `0.027 GB` unattributed, `6/6` NVMe session spills (`4.51 GB`, `0` failed), and `0` errors or stale rounds.

Greedy requests matched `4/4` byte-exact across non-stream and streaming endpoints. Clean and abrupt mid-stream disconnects freed slots immediately with `0` leaks and `4/4` clean recovery.

### Canonical StairCut target step timings (`ops/prices/hy4-flash/hy41-3.56.dgx-spark.json`)

Measured median of 7 CUDA-graphed verify+commit passes (`step_ms = 5.61 ms`, DFly2.1 7-token draft `5.41-5.51 ms`):

| Context bucket | Plain (ms) | Chain M=2 | Chain M=4 | Chain M=6 | Chain M=7 | Chain M=8 | DFly2.1 draft |
|-|-|-|-|-|-|-|-|
| `0` (`1.5k`) | 38.18 | 45.30 | 58.31 | 68.32 | 73.99 | 79.02 | 5.41 |
| `4096` (`3.6k`) | 38.89 | 46.00 | 57.46 | 67.84 | 73.68 | 77.23 | 5.51 |
| `16384` (`12k`) | 39.18 | 46.76 | 57.73 | 68.19 | 72.94 | 78.43 | 5.45 |
| `65536` (`40k`) | 39.02 | 47.46 | 59.06 | 68.60 | 71.79 | 77.42 | 5.48 |

## Running

Switch to `hy41-3.56` with `ops/use-profile.sh hy41-3.56`, or pick Hy4.1-flash in TandemApp's Setup Guide. The profile downloads `0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5` into `~/models/hy41-flash-exl3-3.5` with no Hugging Face token and no separate drafter asset. It sets `--drafter mtp --k 12`, `QSE_PARALLEL=8`, `MAX_LEN=262144`, `QSE_KV_POOL=on`, `VISION=on`, `MEM_CEILING_GIB=79`, `MEM_PEAK_GIB=81`, and `QSE_RUNNER_PRICED_CUT=0`.

Clients control reasoning through OpenAI-compatible `reasoning_effort`. Pass `"none"` to turn thinking off, or `"low"`, `"medium"`, `"high"`, `"xhigh"`, or `"max"` to enable it. Because Hy4.1-flash's `chat_template.jinja` defines `no_think` and `high`, the tokenizer maps `"xhigh"` and `"max"` to `"high"`.

## License

The weights carry the Tencent Hy License, Version 1.0 (`LICENSE` in the pack, including Section 10 for large Model-as-a-Service deployments). TandemEngine itself is AGPL-3.0 or commercial.

## What is not measured

- Direct unquantized BF16-vs-pack KL divergence. The pack's held-out check reports 5-domain full and assistant-only perplexity plus ground-truth next-token top-1.
- Standard `tools/parallel_card.py` (`card-v1`) 3-run HTTP benchmark rows and full 69-scenario `tool-eval-bench` runs.
- Context lengths past `262,144` tokens. The checkpoint config lists `1,048,576`, while TandemEngine serves `262,144`.
- `bench_structured` structured-output matrix (`card.json` keeps `structured: false`).
