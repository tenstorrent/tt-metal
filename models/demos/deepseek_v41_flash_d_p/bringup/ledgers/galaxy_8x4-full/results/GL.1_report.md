# GL.1: CPU goldens at 512k for layers 0-2 (prepared; the long passes run in the next task)

OWNER 2026-12-16. Layer 2 is the first index / KV source: at a 512k history its block top-k, its history sends
(gather engine) and its sparse attention over the whole history are compared with the full-precision CPU reference.
This task adds the rung, the golden script, a smoke run of it, and the device test. The long CPU passes and the device
run are not done here.

## Rung

Spec `bringup/ledgers/galaxy_8x4-full/spec.yaml`, ladder:

| rung | seq | chunk | layers | text | dumps | golden dir |
|---|---|---|---|---|---|---|
| `s524288_l02` | 524288 | 8192 (64 chunks) | 0, 1, 2 | agentic_cc | last chunk: layer outputs (+ layer 0's input, `embed`); final state of every layer; fixed-state snapshot at 516096 | `<paths.golden>/s524288_c8192` (+ `-official`) |
| `s16384_l02` (smoke) | 16384 | 8192 (2 chunks) | 0, 1, 2 | agentic_cc | the same | `<paths.golden>/s16384_c8192` (+ `-official`), generated here |

- **Chunk: 8192.** The device serves 8192-row chunks: single 8192 and packed 4 x 2k, and every ladder runs
  `BRINGUP_CHUNK=8192`. Two more reasons: 524288 is not a multiple of 5120, and the single gather engine needs a chunk
  of at least 8192 (`SINGLE_GATHER_MIN_CHUNK`). The golden tool, drift and e2e limits accept any chunk.
  **Spec validation refused 8192 rungs** because of the F67 default `serving.max_chunk: 5120` (the owner's limit on
  the serving chunk). The spec now sets `serving.max_chunk: 8192`, with a comment that cites this brief. **The owner
  should confirm this.** The fallback is 5120: `s522240_l02`, 102 chunks, half of deploy.seq 1044480. It would lose
  the single gather engine, which needs an 8192 chunk.
- `Spec.validate()` returns `[]`. ledger_gen was not run: nothing generated depends on the new rungs, and the next
  task's gate runs the script.
- Side effect: `hooks._max_seq` takes the longest ladder rung, so every model load now builds its position tables for
  524288 positions instead of 56320. The packed and LF.1 gates already load at 1032192 through BATCH_MAX_SEQ. A
  resident model held at a shorter seq will be loaded again once.

## Text

`agentic_cc` (reference/texts.py F287): 38 Claude Code sessions from nvidia/Open-SWE-Traces, rendered with the
checkpoint's chat template. 1,076,193 real tokens, sha256 `bffdee742ae2...`, cached at
`$ART/input/texts/agentic_cc.json`. This is the text the ladders use with `BRINGUP_POS_TOKENS=agentic_cc`. The rung
takes its first 524288 tokens. A text shorter than its rung is refused (`rung_tokens`): never a repeated text. The
smoke golden's 16384 ids equal the text's first 16384.

## Golden tooling changes (NON-MODEL CHANGE, framework golden tooling)

`models/demos/common/bringup/reference/`. The brief allows these paths. A rung without the new keys behaves exactly
as before.

- `generate_golden.py`
  - A rung that owns its golden may set `layers`; the golden then holds only those layers (`golden_layers`). Before,
    it always took the spec's subset: all 40 layers on this run.
  - A rung may set `text` (`rung_tokens`). The manifest records `text_name` and `text_sha256`.
  - A rung may set `layer0_input: dumped`. Layer 0's block input and the model-level `embed` (both the token
    embedding, which the ladder computes itself and drift never reads) are then stored at the dumped chunks only. At
    512k this saves 43 GB plus 11 GB native.
- `drift.py` (`official_golden_entries`): a plain rung (a layer range from 0, no golden prefix, not the contract rung,
  not ending at the model's last layer) replays exactly what `generate_golden --numerics official` computed. Drift
  then reads its entries from `<rung dir>-official`, when that golden matches in numerics, seq, chunk, layers and
  tokens, instead of a third CPU pass (512k: about 2 h). **Checked:** on the smoke rung, a full replay through
  `replay` + `entries` gave entries identical to the fast path (11 of 11, exact equality of the JSON values).

## Commands: `results/GL.1_golden.sh`

```
RUNG=s524288_l02 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh
```

1. Both passes start together, with `BRINGUP_CPU_THREADS=16` (DS41-241: the fp32 sums depend on the thread count):
   - `nice -n 19 taskset -c 0-15,32-47 python -m models.demos.common.bringup.reference.generate_golden --spec <spec> --rung <rung> --numerics native`
   - `nice -n 19 taskset -c 16-31,48-63 ... --numerics official`
   - Each pass records metrics under `<task>_native` / `<task>_official`, so two processes never rewrite one metrics
     file.
2. The script waits on both pids. Then `generate_golden --set` verifies the native golden's content hash and writes
   `drift-<rung>.json` from the official golden. Last, `reference.golden sync` copies the shared copy to the
   node-local mirror (F260).
3. Logs, pids and rcs go to `/scratch/$USER/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/gl1/<rung>/`. A
   waiter (rule 25) waits on `native.rc`, `official.rc` and `set.rc`. A failed pass leaves `<dir>.partial`, and the
   script exits 1.

## Smoke: `RUNG=s16384_l02`, the script end to end, final code

| pass (concurrent) | chunk 0 [0, 8192) | chunk 1 [8192, 16384) | total incl. load + writes |
|---|---|---|---|
| native (fp32) | 81.4 s | 85.3 s | 195 s |
| official (bf16) | 97 s | 99 s | 210 s |
| `--set` (verify + drift from the official golden) + mirror sync | | | ~20 s |
| script wall | | | **233 s** |

An earlier smoke, before the `embed` change, timed 90 / 94 and 102 / 101 s, and its drift values were the same.

The script writes what the device test reads: `manifest.json` (layers [0, 1, 2], `text_name`), `metadata.json`
(16384 token ids), `chunk_01/layer_0{0,1,2}.safetensors` (`out`; layer 0 also `in`), `kv_cache/layer_{0,1,2}.safetensors`
(window_kv; engram_tail; layer 2's compress_kv, compress_partial, index_k, topk_idx) and `drift-s16384_l02.json`.
Drift on the smoke rung, the official reference's rel vs native (one bf16 rounding is 0.00166):

| entry | drift |
|---|---|
| `layer_L00` | 0.0289 |
| `layer_L01` | 0.0371 |
| `layer_L02` | 0.0537 |
| `state_window_kv_L00..L02` | 0.028 / 0.035 / 0.043 |
| `state_compress_kv_L02` | 0.101 |
| `state_index_k_L02` | 0.119 |
| `state_topk_idx_L02` | overlap 0.9215 |
| `state_engram_tail_L01` | overlap 1.0 |
| `state_compress_partial_L02` | exactly 0 (zero target) |

## Extrapolated CPU time (both passes concurrent, 16 cores each)

The per-chunk cost is the smoke's base cost (native ~83 s, official ~98 s) plus the one part that grows with the
history: layer 2's indexer, which scores every compressed key (ratio 2: end / 2 keys) for each of the 128 64-query
blocks of a chunk, plus its top-k over them. The sparse attention reads window + 512 rows a query, which is constant.

Microbenchmark of the reference's own indexer loop body (`/tmp/gl1/idx_bench.py`: `K.index_score_tile`, relu x
weights, head sum, `lowest_index_topk`), both precisions at once on the two core halves:

| precision | 65536 keys | 262144 keys | 524288 keys | per key, per 64-query block |
|---|---|---|---|---|
| fp32 (native) | 0.092 s | 0.367 s | 0.750 s | 1.43 µs |
| bf16 (official) | 0.065 s | 0.241 s | 0.535 s | ~1.0 µs |

A chunk ending at `e` adds about 128 x c x e/2. Summed over the chunks:

| golden | chunks | native | official | wall (concurrent) |
|---|---|---|---|---|
| 512k (`s524288_l02`) | 64 | 64 x 83 + 1560 s = **6870 s (1.9 h)** | 64 x 98 + 1090 s = **7360 s (2.0 h)** | **~2.1 h** (+ ~3 min set / sync) |
| 1M (`s1040384`, 127 chunks) | 127 | 10540 + 6090 = 16630 s (4.6 h) | 12450 + 4260 = 16710 s (4.6 h) | ~4.7 h |

For 1M: s1048576 (128 chunks, 4.7 h) would pass deploy.seq 1044480. s1040384, the largest whole number of 8192
chunks within it, keeps the device's served capacity. agentic_cc has 1,076,193 tokens, enough for either.

Host RAM per pass: dense weights of 3 layers, a few GB. State at 512k: compressed KV 0.5 GB, index keys 0.13 GB,
top-k ids 1.1 GB. Peak about 20-30 GB a process; the box had 183 GB available with the resident model loaded.

## Disk

| golden | native | official | total |
|---|---|---|---|
| 512k | last chunk 2.85 GB (layer 0 in + out 1.34, layers 1 / 2 out 0.67 each, embed 0.17) + final states 1.75 GB (layer 2: compress_kv 0.54, index_k 0.13, topk_idx 1.07) + 63 x 33 KB ids = **~4.6 GB** | bf16 floats: 1.43 + 1.41 GB = **~2.9 GB** | ~7.5 GB on /data, the same again in the /scratch mirror |
| 1M | ~6.4 GB | ~4.2 GB | |
| smoke (measured) | 2.8 GB | 1.4 GB | |

Without `layer0_input: dumped`, 512k would have added 43 + 11 GB native and 21 + 5 GB official.

## Device test: `tests/packed/test_long_golden_l02.py`

- **Load:** a model of layers 0-2 through the model's loader (`hooks.device_model`, BATCH_SHARED: its own load, one
  per gate). `BATCH_MAX_SEQ = 524288`. Must run with `BRINGUP_CHUNK=8192`; the test asserts the load's chunk equals
  the golden's.
- **Run:** one request, every chunk from 0 on the device (`state.note_tokens`, `begin_chunk`, `embed`,
  `model.layer`), the golden's tokens, the device's own history.
- **Checks:**
  - `err_layer_L00..L02`: the last chunk's outputs vs the golden.
  - `check_states`: every state over every position (layer 2's compress_kv, index_k and topk_idx over all 512k
    positions, the window rings, the engram tail).
  - Limits: calib x the drift of the same comparison (`drift-<rung>.json`, testing/e2e_limits), never a number.
- **Long paths asserted:**
  - `LG_PATHS=forced` (default): the block top-k on every eligible indexer call (`force_block_select(True)`; every
    eligible decision must take it, and the BSEL_CHECK count must equal the decisions taken) and the gather engine on
    every chunk with a history (`GATHER_ENGINE_ALWAYS=on`; `single_gather.STATS["chunks"]` must reach n_chunks - 1).
    The shipped thresholds would not run them at 512k (DS41-589): the block top-k is due only at the last chunk, the
    engine only from 917504.
  - `LG_PATHS=served`: the gate's environment as it is; every due decision must take the block top-k (for 1M).
  - Metrics: `lg_paths_on`, `lg_block_topk_calls`, `lg_engine_chunks`, `lg_prefill_seconds`.
- `LG_RUNG=s16384_l02` runs it against the smoke golden, which exists now.
- Command, for the next task:
  ```
  python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \
    "BRINGUP_CHUNK=8192 <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \
     models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_golden_l02.py"
  ```
- **Not run on the device** (brief). Checked by `py_compile` plus the names it imports from the framework and from
  tt/indexer.py, tt/model.py and tt/single_gather.py (BSEL_CHECK, force_block_select, use_block_select's helpers,
  blocks, max_seq, STATS).

## The GL.1 gate cannot pass as written (DS41-588)

`gate GL.1 --check` refuses its own command before running it:
- "device gate runs 'python -m pytest' on device code directly"
- "device gate does not use scripts/run_safe_pytest.sh or scripts/tt-probe.sh"

Cause: tasks.yaml marks GL.1 `device: true`, and core/gate.py `_python_touches_device` cannot resolve `-m pytest` to a
file (so it answers True), although `_is_direct_pytest` exempts `--collect-only` (F115).

Fix, outside this task's paths:
- `device: false` on GL.1 (a collect-only gate opens no device), or
- skip COLLECT_ONLY in `_python_touches_device`.

Both parts of the command hold: the script is non-empty, and the test file compiles and imports. I did not run
`python -m pytest --collect-only` by hand (agent rule 3).
