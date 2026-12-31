# Hy4.1-flash in TandemEngine

![Hy4.1-flash in TandemEngine v0.26.0 and TandemApp v0.21.0](media/release-v0.26.0-hero.png)

TandemEngine serves [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (`hy_v4_flash` family) on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory) from three standalone public EXL3 packs: [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.65`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.65) (`hy41-3.65`, recommended), [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-4.18`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-4.18) (`hy41-4.18`, closest to BF16), and [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5) (`hy41-3.56`). Every pack is public and needs no Hugging Face token.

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

## Standalone EXL3 packs and direct BF16 fidelity

All three profiles convert [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (`0db36964`) with `exllamav3` 1.6.7 (`mul1`), bundle the embedded 5-layer DFly2.1 drafter and 27-layer SigLIP2 vision tower inside the main shards, and share the exact same four `K=5` `target="stored"` Engram tables (`40.92 GB`; `ops/fetch_weights.py` hardlinks identical tables across packs on disk):

| Profile | Hugging Face pack | Disk / GPU weights | 5-domain assistant KL / BF16 top-1 (peaked) | Templated WT2 KL / top-1 | Raw WT2 KLD-100 KL / top-1* |
|-|-|-|-|-|-|
| `hy41-3.65` (recommended, H8, K6 DFly2.1/ViT) | [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.65`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.65) | `114.67 GB` / `~70.5 GiB` (`66.9 GiB` trunk) | `0.01626` / `96.40 %` (`98.62 %`) | `0.04047` / `92.35 %` | `0.20038` / `86.64 %` |
| `hy41-4.18` (closest to BF16, H8, K6 DFly2.1/ViT) | [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-4.18`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-4.18) | `124.78 GB` / `~79.9 GiB` (`76.4 GiB` trunk) | `0.00971` / `97.17 %` (`98.86 %`) | `0.02474` / `93.97 %` | `0.15791` / `88.35 %` |
| `hy41-3.56` (compact, H5, K3/K5 DFly2.1, K5 ViT) | [`0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5) | `112.40 GB` / `68.4 GiB` | `0.02225` / `95.68 %` (`98.23 %`) | `0.05827` / `91.11 %` | `0.24708` / `85.36 %` |

\*5-domain assistant (`110,320` tokens across prose, chat, code, thinking, and tool calling) and templated WikiText-2 (`20,400` tokens) are exact same-engine FP32 comparisons against BF16 (`tencent/Hy4.1-flash@0db36964`). Raw WikiText-2 KLD-100 (`25,500` tokens) scores cross-engine against `jabbatheduck/basalt-kld/hy41flash-bf16-base.kld` (verified base PPL `31.740`, `add_bos=False`).

- `hy41-3.65` and `hy41-4.18` use balanced multi-domain calibration (`360 x 2,048` rows, `661,488` active tokens, `-mae 0.25 -mar 750000`, `0 / 20,992` zero-hit experts, only `0.22 %` below 1,536 hits), promote six sensitive routed-expert `down_proj` layers (`1, 2, 21, 25, 36, 41`), keep `q_b_proj`, `kv_b_proj`, indexer `query_projection`, layer-0 MLP, shared experts, latent projections, sparse `o_proj` (all 42 `o_proj` in `4.18`), and `lm_head` at 8 bits, and keep DFly2.1 and SigLIP2 ViT at 6 bits. Both pass `1,968 / 1,968` structural audit (`0` problems), EOT top-1 `p = 1.0000`, and resident smoke (`66.9 GiB` and `76.4 GiB` on one 96 GB GPU).
- `hy41-3.56` (pinned at `fbfd275a2d35ede6ee7eec99e8f044f420d9d914`, `112.40 GB`) passes `1,968 / 1,968` structural audit (`0` problems), EOT top-1 `p = 1.0000`, `430 / 430` `R83` prompt-order checks, and `48 / 48` bit-exact `self_check` rows on DGX Spark GB10.

Per-domain assistant-turn fidelity across five held-out 16-row sets (`110,320` assistant tokens total):

| Domain (assistant) | `hy41-3.65` KL / BF16 top-1 / PPL | `hy41-4.18` KL / BF16 top-1 / PPL | `hy41-3.56` KL / BF16 top-1 / PPL |
|-|-|-|-|
| Prose (`conv2048`, 27,578 tok) | `0.00851` / `96.91 %` / `3.377` | `0.00499` / `97.67 %` / `3.384` | `0.01126` / `96.25 %` / `3.378` |
| Chat (`chat2048`, 32,352 tok) | `0.03691` / `92.75 %` / `7.125` | `0.02283` / `94.24 %` / `7.077` | `0.05368` / `91.41 %` / `7.254` |
| Code (`code2048`, 13,587 tok) | `0.00336` / `98.66 %` / `1.686` | `0.00228` / `99.02 %` / `1.685` | `0.00500` / `98.11 %` / `1.680` |
| Thinking (`think2048`, 30,224 tok) | `0.00875` / `98.39 %` / `1.680` | `0.00435` / `98.69 %` / `1.676` | `0.00963` / `98.12 %` / `1.669` |
| Tool calling (`tools2048`, 6,579 tok) | `0.00835` / `98.37 %` / `2.442` | `0.00504` / `98.72 %` / `2.436` | `0.00732` / `98.12 %` / `2.437` |
| **Total (110,320 tok)** | **`0.01626` / `96.40 %` / `3.126`** | **`0.00971` / `97.17 %` / `3.119`** | **`0.02225` / `95.68 %` / `3.135`** |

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

Switch to `hy41-3.65` (recommended), `hy41-4.18` (closest to BF16), or `hy41-3.56` with `ops/use-profile.sh <profile>`, or pick Hy4.1-flash in TandemApp's Setup Guide. Each profile downloads its standalone public Hugging Face pack into `~/models/hy41-flash-exl3-*` with no Hugging Face token and no separate drafter asset (identical Engram tables are shared on disk across profiles). Profiles set `--drafter mtp --k 12`, `QSE_PARALLEL=8`, `MAX_LEN=262144`, `QSE_KV_POOL=on`, `VISION=on`, `QSE_RUNNER_PRICED_CUT=0`, and pack-matched `MEM_CEILING_GIB`/`MEM_PEAK_GIB` (`81/83` for `hy41-3.65`, `91/93` for `hy41-4.18`, `79/81` for `hy41-3.56`).

Clients control reasoning through OpenAI-compatible `reasoning_effort`. Pass `"none"` to turn thinking off, or `"low"`, `"medium"`, `"high"`, `"xhigh"`, or `"max"` to enable it. Because Hy4.1-flash's `chat_template.jinja` defines `no_think` and `high`, the tokenizer maps `"xhigh"` and `"max"` to `"high"`.

## License

The weights carry the Tencent Hy License, Version 1.0 (`LICENSE` in the pack, including Section 10 for large Model-as-a-Service deployments). TandemEngine itself is AGPL-3.0 or commercial.

## What is not measured

- Live DGX Spark GB10 serving speed, `self_check`, and StairCut price tables for `hy41-3.65` and `hy41-4.18` (both packs learn StairCut prices online until measured `.dgx-spark.json` price tables are recorded).
- Standard `tools/parallel_card.py` (`card-v1`) 3-run HTTP benchmark rows and full 69-scenario `tool-eval-bench` runs.
- Context lengths past `262,144` tokens. The checkpoint config lists `1,048,576`, while TandemEngine serves `262,144`.
- `bench_structured` structured-output matrix (`card.json` keeps `structured: false`).
