# Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
is a clean-base `Qwen4-35B-A3B` quantized with FITQ 2.0 at 5.70 bpw: 20 shards, 63.8 GiB on disk,
24.82 GiB of text decoder weights (`gpu_vram_gib` 24.82) plus a 38.15 GiB exact-BF16 PLE n-gram
table that stays host-mapped rather than copied to the GPU.

TandemEngine's `qwen4_moe` loader selects the native FITQ 1.0/2.0 path from the model directory
contents: a folder containing `fitq_manifest.json` (and `model-*.safetensors`) or `model.fitq`
dispatches to `engine/models/qwen4_moe/fitq_loader.py` via `names.load`
(`engine/models/qwen4_moe/names.py`).

## Fetch the pack

```bash
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

The folder carries `fitq_manifest.json`, `model-00001..00020-of-00020.safetensors`,
`model.safetensors.index.json`, `config.json`, and the tokenizer files
(`tokenization_qwen4.py`, `tiktoken.model`, `tokenizer_config.json`).

## Serve (direct process)

```bash
export TANDEM_ENGINE_QWEN4_PLE_MODE=warm      # PLE table mmap (auto maps to warm)
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto   # auto -> mxfp8 expert banks
export TANDEM_ENGINE_QWEN4_HC_INT8=0
export TANDEM_ENGINE_QWEN4_MTP_DEPTH=1        # use embedded MTP layer-0 head

python -u server/app.py \
  --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --drafter mtp \
  --host 127.0.0.1 --port 8000 \
  --max-len 32768 --default-max-tokens 4096
```

Notes:

- **Experts:** The FITQ loader decodes routed-expert matrices from FITQ codes and re-packs them
  on device into MXFP8 banks (`QWEN4_EXPERTS_FMT=auto` selects `mxfp8`). BF16 experts are ~64 GiB
  and do not fit the default serving profile.
- **PLE table and CUDA graphs:** For `exact` records in a FITQ 2.0 pack the loader builds a
  `ShardedSafetensorsNGramTable` over the shard files (`warm` mmaps them read-only in host page
  cache; `cold` uses `pread` plus CLOCK cache). Because host-mapped PLE lookups sync to the host,
  `qwen4_moe` automatically disables CUDA graphs when a FITQ 2.0 manifest has host-mapped `exact`
  PLE shards. `packedrow` PLE tables are not supported. If a profile sets `QSE_PAGE_CACHE_DROP`
  for the weights directory, expect first-use page faults on the table.
- **MTP:** The loader decodes MTP layer-0 (`fitq_loader.py`, `load_fitq`). With
  `TANDEM_ENGINE_QWEN4_DFLASH2_CKPT` empty and `TANDEM_ENGINE_QWEN4_MTP_DEPTH=1`, `--drafter mtp`
  uses that MTP head; otherwise it falls back to the lookup drafter.
- **Vision:** FITQ packs are served text-only (`has_vision=False`). `qwen4_moe`'s vision hook
  returns a no-op tower on FITQ folders even when `config.json` retains `vision_config`, so
  startup succeeds without `--vision off`.
- **Environment knobs:** Engine knobs use the `TANDEM_ENGINE_` prefix (`TANDEM_ENGINE_QWEN4_*`);
  `QWEN4_FITQ_TRACE=1` is a diagnostic `os.environ` flag that logs per-layer decode timing.

### Serving through `ops/start.sh` (profile)

Because FITQ 2.0 packs ship `model.safetensors.index.json`, `ops/use-profile.sh`'s `weights_ok`
verifies all 20 shard files automatically when `QSE_WEIGHTS_FILES` is empty and
`QSE_WEIGHTS_ALSO="fitq_manifest.json"` is set after sourcing `_qwen4.env`. Place profile
overrides after `. "${REPO}/ops/profiles/_qwen4.env"` so `_qwen4.env` does not reset
`QSE_WEIGHTS_ALSO`, `TANDEM_ENGINE_QWEN4_DFLASH2_CKPT`, or `QSE_ASSETS`:

```bash
QSE_WEIGHTS=qwen4-35b-a3b-fitq2-5.7bpw
QSE_WEIGHTS_HF=0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_DIR=/path/to/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_GB=63.8
QSE_MEM_NEED_GIB=90
MEM_CEILING_GIB=112
MEM_PEAK_GIB=108
. "${REPO}/ops/profiles/_qwen4.env"
QSE_WEIGHTS_ALSO="fitq_manifest.json"
QSE_ASSETS=""
TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto
TANDEM_ENGINE_QWEN4_PLE_MODE=warm
TANDEM_ENGINE_QWEN4_HC_INT8=0
TANDEM_ENGINE_QWEN4_MTP_DEPTH=1
TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=
QSE_ENGINE_FLAGS="--model ${QSE_WEIGHTS_DIR} --drafter mtp --vision off"
VISION=off
QSE_PACK_VISION=off
```

Run `QSE_PROFILE_OVERRIDE=qwen4-fitq2-5.7 bash ops/start.sh`. On a cold FITQ start the decode plus
MXFP8 expert repack can approach `start.sh`'s 600 s `/health` timeout; direct `server/app.py`
launch has no startup timeout.

## Tests

```bash
python tests/test_qwen4_fitq_decode.py
python tests/test_qwen4_fitq2_decode.py
```

- `tests/test_qwen4_fitq_decode.py`: FITQ 1.0 golden vectors, FWHT/unrotate round-trip,
  `FitqInt8RowTable` decode.
- `tests/test_qwen4_fitq2_decode.py`: FITQ 2.0 conformance vectors (`tests/fixtures/fitq2_vectors/`),
  exact-bit checks for signs/exact/packed/plain8/int8row, sharded-vs-single equality, exact BF16 PLE
  via `ShardedSafetensorsNGramTable`, MTP key parsing, reader security/boot guards, and end-to-end
  `names.load()` + `describe()` CPU forward parity.

## Quality reference and what is not measured yet

- **QuantMark quality reference (raw FITQ 2.0 checkpoint, HF `3040b071`):** `fast_core` top-1
  **93.887%**, `macro_all_kl` **0.017444** (top-20 lower bound), fidelity **98.27%**, effective
  bpw **6.084** (`kindlingai/quantmark#49`). Note that TandemEngine currently re-packs routed
  experts to block-32 MXFP8 on load (~38 GiB experts + 38.15 GiB host-mapped PLE + ~3 GiB dense,
  ~79 GiB total on 121 GiB GB10); post-repack quality delta vs raw FITQ 2.0 has not been measured
  yet.
- **DGX Spark GPU serving throughput:** Full-model prefill, decode, and MTP acceptance benchmarks
  for the 5.70 bpw FITQ 2.0 pack have not been measured on TandemEngine yet. No throughput numbers
  are claimed.
