# DeepSeek-V4.1-Flash: long-history CPU goldens (layers 0-2)

Owner 2026-12-16. Context for anyone running these goldens on another machine.

## Why

- The CPU golden (full-precision reference) exists only up to 56,320 tokens (`s56320_c5120`, all 40 layers). A full
  40-layer golden at 1M would take days of CPU.
- The model's long-history paths only switch on at long history:
  - **block top-k**: the indexer pre-selects key blocks above a key-count threshold that depends on the path
    (`BSEL_MIN_AUTO` in `tt/indexer.py`). Layer 2 compresses 2 tokens into a key, so:
    - single request: 262,144 keys = 524,288 tokens;
    - packed chunk: 196,608 keys, ~393k tokens;
  - **the gather engine**: the device-side history transfer. A packed chunk uses it when its longest request
    history is >= 393,216 tokens, or when >= 4 requests are each >= 229,376. A single 8192-token request uses it
    from 917,504.
  - **sparse attention over a long gathered history.**
- Until now these paths were checked only two ways, and neither is against the truth at a real long history:
  - forced on at 51k against the golden;
  - off-vs-on self-consistency at 262k and 1M.
- Layers 0-2 are enough to reach them: layer 2 is the first KV / index source. Its block top-k, its history
  transfers and its sparse attention over the whole history are exactly the long-history paths. Three layers cost
  about 3/40 of the full model a chunk, so a 512k golden takes hours, not days.

## What exists

| Item | Detail |
|---|---|
| Rung `s524288_l02` (spec ladder) | 512k history; layers 0, 1, 2; 64 chunks of 8192; text `agentic_cc` (38 real Claude Code sessions, 1,076,193 tokens; never a repeated text); `test_chunk: true` (8192 for this test rung only; `serving.max_chunk` stays 5120). Dumps: the last chunk's layer outputs (and layer 0's input), the final state of every layer. |
| Rung `s16384_l02` | The same form over 2 chunks: a smoke. |
| Golden tooling (`models/demos/common/bringup/reference/`) | `generate_golden.py`: a rung may set its own `layers`, its `text`, and `layer0_input: dumped` (saves ~54 GB at 512k). `drift.py`: for a plain layer range from 0, the accuracy margin is read from the official golden instead of a third CPU pass. |
| Script `bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh` | Runs both passes concurrently, then `--set` (drift) and the node-local mirror sync. |
| Device test `tests/packed/test_long_golden_l02.py` | One request, single path (1x8k), layers 0-2. 64 chunks from 0 on the device, building its own history. Compares the last chunk's layer outputs and every state (window rings, layer 2's compressed KV, index keys, top-k ids over every position) with the golden, within calib x the official reference's drift. |

The two passes are:
- **native**: fp32, the target;
- **official**: bf16, the reference's shipped arithmetic, which gives the margin for the limits.

## How the device test checks the long paths

- **`LG_PATHS=forced` (default).** At 512k a single request does not reach the shipped thresholds: block top-k
  needs position 524,288 at layer 2's ratio, and the single gather engine needs 917,504. So the test forces block
  top-k on every eligible indexer call and the gather engine at every history, and asserts that both ran. Both are
  exact (block top-k up to score ties; the engine only moves data), so the golden judges them.
- **`LG_PATHS=served`** runs the gate's environment as is. At 1M the thresholds choose both paths.
- **Packed chunks (4x2k)**: the section "Packed 4x2k" below. At 512k a request the shipped thresholds take the
  engine and the block top-k there without forcing. 8x1k is not covered.

## Running it

```
RUNG=s524288_l02 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh
```

- **Threads: keep 16 per pass.** The reference's fp32 sums depend on the thread count (DS41-241), so every pass of
  one golden must run with the same count. A bigger machine helps by running more passes or rungs at once (e.g.
  512k and 1M, native and official: four 16-thread processes), not more threads a pass.
- **Core pinning.** The script pins the two passes with `taskset -c 0-15,32-47` and `16-31,48-63`. That is the
  32-core / 64-thread EPYC 9354P layout of the Galaxy hosts (physical core n has SMT sibling n+32). Adjust it to the
  machine's topology.
- **Inputs it needs:**
  - this repo at this commit, with `python_env`;
  - the HF checkpoint at revision `5254448103b6254fc646dacbca1cbbf20e9216c1` (`paths.art`/`hf_full`; only layers
    0-2 are read, but the loader opens the checkpoint);
  - the `agentic_cc` text (`reference/texts.py`; cached at `$ART/input/texts/agentic_cc.json`, built from
    nvidia/Open-SWE-Traces).
- **Output.** Under `paths.golden`: `s524288_c8192/` and `s524288_c8192-official/`. Copy both to the shared golden
  path that the Galaxy's mirror syncs from, then run
  `python -m models.demos.common.bringup.reference.golden sync --spec <spec> --rung s524288_l02` on the Galaxy.

Cost (Galaxy host, 2 x 16 threads, concurrent). The per-chunk time grows with the history (layer 2's indexer scores
every earlier key):

| Rung | CPU time | Basis | Disk |
|---|---|---|---|
| smoke | 83 s a chunk (native), 98 s (official) | measured | measured 2.8 + 1.4 GB |
| 512k | 2.23 h, both passes (native 8044 s, official 8030 s) | measured; the chunk time grows from 83-98 s at the start to 168-174 s near 500k | measured 4.3 + 2.7 GB |
| 1M (`s1040384`, 127 chunks; still to be added) | ~6 h, both passes | estimate: the 512k growth extended linearly to ~255 s a chunk at 1M | ~10.6 GB (estimate) |

Host RAM: about 20-30 GB a pass.

## Next

1. 512k: generate the golden (task GL.2), then run the device test (GL.3).
2. If 512k passes: a 1M rung of the same form.
   - The packed 4x2k requests use text offsets 0 / 8192 / 16384 / 24576 so that the same requests extend to 1M
     (`s1040384` + 24576 <= the text's 1,076,193 tokens). Their slices match at ~0.35 % of positions by chance (longest
     equal run 28 tokens): every request's history is its own.
   - 1M resumes from the 512k golden, it does not start over: each 512k golden stores every layer's final state at
     524288, and a run continued from that stored state (load_state) is bit-exact with an uninterrupted one, for both
     passes at their stored dtypes (checked on 2+1 chunks of 2048, 16 threads). Nothing more needs to be dumped. Still
     to build with the 1M rungs: a `resume_from: <512k rung>` option in generate_golden (load the source's final state,
     start at its seq; refuse a different text, offset, chunk, layers, numerics or thread count). Same machine kind and
     16 threads a pass as the 512k goldens (DS41-241).
3. Packed 4x2k: generate the four goldens on bgdepyc01 (below), copy them back, run the device test.

## Packed 4x2k (GL.4)

### Why

- On a packed chunk the shipped thresholds take the long-history paths at 512k a request, without forcing:
  - the gather engine: longest history >= 393,216 (`GATHER_ENGINE_MIN_HIST`);
  - the block top-k: >= 196,608 keys (`INDEXER_BLOCK_SELECT_MIN_PACKED` auto); layer 2 has 261,120 keys at 522,240.
- Each request needs its own history and its own golden, so a request that read another slot's history fails.

### Rungs (spec ladder)

| Rung | seq | chunk | text_offset | Golden dir |
|---|---|---|---|---|
| `s524288_c2048_l02_r0..r3` | 524288 (256 chunks) | 2048 | 0 / 8192 / 16384 / 24576 | `s524288_c2048_o<offset>` (+ `-official`) |
| `s4096_c2048_l02_r0..r3` (`smoke: true`) | 4096 (2 chunks) | 2048 | the same | `s4096_c2048_o<offset>` (+ `-official`) |

- All rungs: layers 0-2, text `agentic_cc`, `layer0_input: dumped`, no step dumps.
- Each request takes its own 512k slice of the text. The slices overlap in text but differ at every position.
- The chunk is 2048, a packed segment, under `serving.max_chunk`; no `test_chunk`.
- Each golden holds what the device test reads:
  - the last chunk's layer outputs (and layer 0's input);
  - the final state of every layer;
  - the fixed-size states' snapshot at 522,240, before the last chunk.
- Golden tooling (NON-MODEL, `models/demos/common/bringup/`):
  - `text_offset` slices the text before the rung's tokens are taken. The manifest records it, and an offset whose
    slice runs past the text is refused.
  - The golden dir name carries `_o<offset>`.
  - `BRINGUP_ART`, `BRINGUP_GOLDEN` (with the existing `BRINGUP_HF`) override the spec's paths on another machine.
  - `BRINGUP_SMOKE_CHUNKS=n` gives a `smoke: true` rung n chunks.

### Running on bgdepyc01, step by step

bgdepyc01: 2 x EPYC 7543, 64 cores / 128 threads; NUMA node 0 = CPUs 0-31,64-95, node 1 = 32-63,96-127; 251 GB.

1. This repo at this commit with `python_env`, and `numactl` installed.
2. The inputs, under an artifact root `$ROOT`: the script reads `$ROOT/deepseek_v41_flash_d_p/`.
   - `hf_full/`: the checkpoint at revision `5254448103b6254fc646dacbca1cbbf20e9216c1`. These goldens read only
     `config.json`, `model.safetensors.index.json`, the tokenizer files, `inference/`, `encoding/`, and the shards of
     layers 0-2 and the model-level tensors: `model-000{02,03,04,05,43,47}-of-00048.safetensors` (~118 GB; 47 holds
     layer 1's engram table). `BRINGUP_HF` can point elsewhere.
   - `input/texts/agentic_cc.json` (the text cache, sha256 `bffdee742ae2...`) and `input/prompt.json`: copy both from
     the Galaxy host's `/scratch/$USER/bringup/deepseek_v41_flash_d_p/input/`.
3. The smoke first (4 rungs x 2 passes, 2 chunks each, about 2-3 min):
   ```
   export BRINGUP_ART=$ROOT BRINGUP_GOLDEN=$ROOT/golden_gl4
   SMOKE=1 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.4_golden.sh
   ```
   The script starts with a self-check of its inputs: imports, checkpoint files and pinned hashes, text hash and
   length, prompt, numactl. It names whatever is missing.
4. The goldens (8 passes, 4 at a time):
   ```
   BRINGUP_ART=$ROOT BRINGUP_GOLDEN=$ROOT/golden_gl4 \
       bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.4_golden.sh
   ```
   - Each pass runs 16 threads (DS41-241), pinned with `numactl --cpunodebind=N --membind=N` plus a taskset of 16
     physical cores of node N, at nice 19. That is two passes a node, the nodes interleaved.
   - Per rung, after both passes: `generate_golden --set`, which writes the drift file from the official golden.
   - Knobs: `RUNGS`, `PASSES`, `CONCURRENCY` (default 4).
   - Re-running resumes: a finished golden is reused (F75).
   - Logs, rcs and per-pass metrics: `$ROOT/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/gl4/<rung>/`.
5. Copy back. The script prints the rsync line and the sync commands:
   ```
   rsync -a --info=progress2 $ROOT/golden_gl4/s524288_c2048_o* <galaxy>:/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4/
   # on the Galaxy, in the repo, for r in 0 1 2 3:
   python -m models.demos.common.bringup.reference.golden sync --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --rung s524288_c2048_l02_r$r
   ```
   - `rsync -a` keeps the mtimes that `mirror.json` lists.
   - `sync` verifies each golden and fills the node-local mirror (F260).
- Every pass of these goldens must run on the same kind of machine. Torch's fp32 sums depend on the thread count
  (DS41-241) and may also depend on the CPU's vector unit (Zen 3 AVX2 vs Zen 4 AVX-512). Anything that replays one
  of these goldens (e.g. `handoff golden`) runs on bgdepyc01 at 16 threads.

### Cost

| | Basis | Value |
|---|---|---|
| a 2048 chunk, one pass (Galaxy host, 2 passes at once) | measured, smoke r0 | native 56 / 58 s, official 59 / 59 s |
| smoke r0, script end to end (both passes + `--set` + sync) | measured | 143 s |
| one 512k pass at 2048 (Galaxy host) | estimate: 256 x ~57 s + layer 2's indexer growth (~1,560 s native, ~1,090 s official, GL.1) | ~4.5 h |
| bgdepyc01, 8 passes, 4 at a time | estimate: 2 waves; the 7543's per-pass speed not measured (the smoke there gives it) | ~9 h at Galaxy-host speed, more if a pass is slower |
| disk | estimate from GL.1's 512k (the 2048 chunk stores 1/4 of the last chunk) | ~2.5 GB native + ~1.8 GB official a request, ~17 GB in all |

A 2048 chunk costs ~70% of an 8192 chunk (57 vs 83 s): about 48 s of the reference's chunk time does not scale with
the rows (DS41-591).

### Device test: `tests/packed/test_long_golden_packed_l02.py`

- Uses the one-chunk form; the single-request test (`test_long_golden_l02.py`, LG_BUILD=last) is its model.
- Load: the gate's shared executed-layers load (BATCH_SHARED, F283), `BATCH_MAX_SEQ = 524288`, BRINGUP_CHUNK=8192.
- Setup: request k's golden state before its last chunk goes into slot k (`load_prefix` at 522,240 +
  `load_tokens`).
- Run: ONE 4x2k chunk through the packed path with the shipped settings (nothing forced), layers 0-2.
- Per request:
  - the chunk's layer outputs, split by request (its segment's rows);
  - every state of its slot over every position (window rings, layer 2's compressed KV, index keys, top-k ids);
  - the chunk's own rows (`_chunk_check`).
  - Each is compared with ITS OWN golden, within calib x that golden's drift. This is the single-request test's code;
    metrics carry `_r<k>`.
- Asserted (`lgp_paths_on`):
  - the shipped thresholds took the gather engine on the chunk (longest history 522,240 >= 393,216);
  - they took the block top-k on every due indexer call (keys >= 196,608), at least one;
  - each block top-k call is verified against the plain top-k (mismatches 0).
- Run on the Galaxy, after the goldens are synced:
  ```
  python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \
    "BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \
     models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_golden_packed_l02.py"
  ```
  `LGP_RUNGS=s4096_c2048_l02_r0,...,r3` runs it against the smoke goldens. At 4096 the histories (2048) do not
  reach the thresholds, so `lgp_paths_on` is 0 there: a check of the plumbing only.
