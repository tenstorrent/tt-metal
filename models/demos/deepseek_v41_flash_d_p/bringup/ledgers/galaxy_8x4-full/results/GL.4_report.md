# GL.4: the packed 4x2k 512k golden check, layers 0-2 (built; the long passes run on bgdepyc01)

OWNER 2026-12-16. On a 4x2k chunk at 512k a request, the shipped thresholds switch on the gather engine and the block
top-k. This task builds:
- four request rungs and their smoke;
- the golden tooling for text offsets and for running on another machine;
- a NUMA-pinned golden script for bgdepyc01;
- the one-chunk packed device test.

The long CPU passes and the device run are not done here. LONG_GOLDENS.md, section "Packed 4x2k", is the how-to.

## What was built

| Item | Detail |
|---|---|
| Rungs `s524288_c2048_l02_r0..r3` (spec ladder) | seq 524288 (256 chunks of 2048), layers 0-2, text agentic_cc, `text_offset` 0 / 131072 / 262144 / 393216, `layer0_input: dumped`, no step dumps. Chunk 2048 < serving.max_chunk: no `test_chunk`. Golden dirs `s524288_c2048_o<offset>` (+ `-official`). |
| Smoke rungs `s4096_c2048_l02_r0..r3` | the same, 2 chunks, `smoke: true` (`BRINGUP_SMOKE_CHUNKS=n`: n chunks). |
| `results/GL.4_golden.sh` | Self-check, then a worker per slot (16 physical cores of one NUMA node), a shared job queue of rung x pass, `--set` per rung after both passes, optional mirror sync, copy-back instructions. Details below. |
| `tests/packed/test_long_golden_packed_l02.py` | The one-chunk packed check per request. Details below. |
| `LONG_GOLDENS.md` | "Packed 4x2k" section: why, rungs, bgdepyc01 step by step, copy-back and sync, cost, the device test. |

What the goldens dump is generate_golden's default for these rungs, and it is all the device test reads:
- the last chunk's layer outputs (+ layer 0's input);
- the final state of every layer (window_kv; engram_tail; layer 2's compress_kv, compress_partial, index_k,
  topk_idx);
- the fixed-size states' snapshot before the last chunk, `kv_cache/layer_<i>_at_522240`.

The smoke checked this: its metadata lists `state_snapshots: [2048]`, and `chunk_01/layer_0{0,1,2}` holds `out`.

## NON-MODEL CHANGES (framework golden tooling)

The brief allows these paths. A rung or a run without the new keys or variables behaves as before.

- NON-MODEL CHANGE: `models/demos/common/bringup/reference/generate_golden.py`:
  - `rung_tokens`: `text_offset` takes the text's [offset, offset + seq). It is refused past the end of the text,
    when negative, or without a text.
  - The manifest records `text_offset`.
  - `reuse()` also compares `text_offset`.
  - Upstream PR: none.
- NON-MODEL CHANGE: `models/demos/common/bringup/reference/golden.py`:
  - `rung_dirname(seq, chunk, text_offset)` appends `_o<offset>`, so rungs of one seq and chunk never share a
    golden.
  - `rung_dir` and `golden_units` use it through `rung_src_dirname`.
  - Upstream PR: none.
- NON-MODEL CHANGE: `models/demos/common/bringup/core/spec.py`. Environment overrides:
  - `BRINGUP_ART` replaces `paths.art` (`Spec.art`);
  - `BRINGUP_GOLDEN` replaces `golden_root` (`paths.golden`);
  - `BRINGUP_HF` already existed (`hf_dir`);
  - `BRINGUP_SMOKE_CHUNKS=n` gives a `smoke: true` rung seq = n x chunk (`Spec.rung`).
  - `Spec.validate()` returns `[]`. Upstream PR: none.

## The script, `results/GL.4_golden.sh`

- **Self-check at start.** The run stops with a message naming what is missing.
  - Python imports: torch, safetensors, the framework's golden modules, the hooks, the model's reference; ttnn is not
    needed.
  - The spec's `hf.revision` == 5254448103b6254fc646dacbca1cbbf20e9216c1.
  - `config.json` and `model.safetensors.index.json` sha256 pinned to that revision's files.
  - Every shard of layers 0-2 and the model-level tensors present (vision / aligner / image / MTP shards are never
    read and may be absent).
  - The tokenizer files and `inference/model.py`.
  - The agentic_cc cache: its ids' sha256 equals the pinned `bffdee742ae2...`, and it has at least offset + seq tokens
    for every requested rung.
  - `input/prompt.json`.
  - numactl present when the machine has more than one NUMA node.
- **Slots** are read from `lscpu -p=CPU,CORE,NODE`: 16 physical cores of one node each, nodes interleaved.
  - bgdepyc01: `0 0-15`, `1 32-47`, `0 16-31`, `1 48-63`, i.e. two passes a node.
  - This host: `0 0-15`, `0 16-31`.
  - Workers = min(CONCURRENCY (default 4), slots).
- **Each pass:**
  ```
  BRINGUP_CPU_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  BRINGUP_RECORD_TASK=GL.4_<rung>_<pass> BRINGUP_RESULTS_DIR=<log>/<rung> \
  nice -n 19 numactl --cpunodebind=N --membind=N taskset -c <16 cores of N> \
    python -m models.demos.common.bringup.reference.generate_golden --spec <spec> --rung <rung> --numerics <pass>
  ```
  - Metrics go to the log dir, never to the ledger's results/.
  - Without numactl (one node), the same command without it.
- **After both passes of a rung:** `generate_golden --rung <rung> --set` on the worker's slot.
  - It verifies the native golden's content hash.
  - It writes `drift-<rung>.json` from the official golden: drift.py's GL.1 fast path, no third pass.
- **Mirror sync:** `reference.golden sync` runs only on the Galaxy (no BRINGUP_GOLDEN, smoke at its spec size), or
  with SYNC=1.
- **Summary:** rc and chunk times a pass, then the copy-back rsync line and the Galaxy sync commands.
- **Waiting from elsewhere** (rule 25): `<log>/<rung>/{native,official,set}.rc`; the worker pids are in
  `<log>/workers.pid`.

## Smoke on this machine (the gate's CPU part): one request, `SMOKE=1 RUNGS=s4096_c2048_l02_r0`

| step | time |
|---|---|
| self-check (imports, checkpoint hashes, text hash over 1,076,193 ids, prompt) | ~10 s |
| native, 2 chunks (concurrent with official; cores 0-15) | chunks 56 s / 58 s; 133 s with load and writes |
| official, 2 chunks (cores 16-31) | chunks 59 s / 59 s; 132 s |
| `--set` (hash verify + drift from the official golden) | 6 s |
| mirror sync | 1.5 s |
| script wall | **143 s** |

- Output: `s4096_c2048_o0/` 696 MB, `-official` 352 MB.
- The manifest has `text_offset: 0`, `text_name: agentic_cc`.
- The 4096 ids equal the text's first 4096.
- `state_snapshots: [2048]`.

Drift on the smoke rung (the official reference vs native). These are the limits' source, and they match GL.1's
s16384_l02 smoke:

| entry | drift |
|---|---|
| layer_L00 / L01 / L02 | 0.0284 / 0.0373 / 0.0517 |
| state_window_kv_L00 / L01 / L02 | 0.0288 / 0.0348 / 0.0463 |
| state_compress_kv_L02 | 0.101 |
| state_index_k_L02 | 0.119 |
| state_topk_idx_L02 | overlap 0.967 |
| state_engram_tail_L01 | overlap 1.0 |
| state_compress_partial_L02 | 0 (zero target) |

## Cost of the 512k goldens

DS41-591: a 2048 chunk costs 57 s against 83 s for an 8192 chunk. About 48 s of a chunk is fixed (not profiled).

| | estimate |
|---|---|
| one pass on the Galaxy host | 256 x ~57 s + layer 2's indexer growth (GL.1: ~1,560 s native, ~1,090 s official over a 512k history) = **~4.5 h** |
| bgdepyc01, 8 passes, 4 at a time | 2 waves: **~9 h** at the Galaxy host's per-pass speed. The 7543 (Zen 3, AVX2) is likely slower a core than the 9354P (Zen 4, AVX-512): the bgdepyc01 smoke's chunk times x 256 + the growth give the real figure. |
| host RAM | ~20-30 GB a pass (GL.1), ~120 GB for 4: fits 251 GB |
| disk | ~2.5 GB native + ~1.8 GB official a request, ~17 GB in all |

If 9+ h is too long, profile the fixed per-chunk part of the reference (reference/ds41_ref.py `forward_chunk`) first.
This is outside this task's paths.

## bgdepyc01 command lines

```
cd <repo at this commit>; export ROOT=<artifact root>       # inputs under $ROOT/deepseek_v41_flash_d_p/: hf_full/, input/
export BRINGUP_ART=$ROOT BRINGUP_GOLDEN=$ROOT/golden_gl4
S=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.4_golden.sh
SMOKE=1 bash $S          # 4 smoke rungs x 2 passes, 2 chunks each (~3 min): the self-check + per-chunk speed there
bash $S                  # the 4 request rungs x native + official, 4 at a time, --set per rung
# copy back (the script prints it):
rsync -a --info=progress2 $ROOT/golden_gl4/s524288_c2048_o* <galaxy>:/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4/
# on the Galaxy, in the repo:
for r in 0 1 2 3; do PYTHONPATH=$PWD python -m models.demos.common.bringup.reference.golden sync \
  --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --rung s524288_c2048_l02_r$r; done
```

Inputs to copy to bgdepyc01:
- the checkpoint files the self-check names: `config.json`, the index, the tokenizer files, `inference/`, `encoding/`,
  and shards 02-05, 43, 47 (~118 GB);
- `input/texts/agentic_cc.json` and `input/prompt.json`, from `/scratch/$USER/bringup/deepseek_v41_flash_d_p/input/`
  on the Galaxy host.

## Device test: `tests/packed/test_long_golden_packed_l02.py` (collect-only now; the goldens do not exist yet)

- **Load:** the gate's shared executed-layers load (BATCH_SHARED, `S.layers()`, F283; `BATCH_MAX_SEQ = 524288`,
  BRINGUP_CHUNK=8192). This is the same load as test_long_golden_l02 and the determinism unit.
- **Inputs checked:** four goldens of one form, distinct `text_offset`, last chunks pairwise different.
- **Setup:** request k's golden state at 522,240 goes into slot k (`load_prefix` for layers 0-2, `load_tokens` for
  the engram tails). Every slot has one capacity (DS41-381).
- **Run:** ONE 4x2k chunk (`ChunkDescriptor.packed`, segment k = slot k at [522240, 524288)) with `PACKED=on` and
  the gate's packed env. Nothing is forced. Layers 0-2 only.
- **Per request k:**
  - the layer outputs of its segment's rows (`packed_common.boundary_rows`) vs its golden's last chunk;
  - `check_states` over every position of its slot;
  - `_chunk_check` over the chunk's own rows.
  - The comparison code is test_long_golden_l02's. The limits are calib x that golden's drift.
  - Every metric carries `_r<k>` before `_limit`, so the gate pairs each metric with its limit.
- **Paths (`lgp_paths_on`):**
  - The shipped rule picks the gather engine (`PACKED_GATHER_ENGINE` on, `gather_engine.pick([522240] x 4,
    393216)`), and `gather_hide.STATS["engine_chunks"]` rose by 1.
  - Every due indexer decision (keys >= the packed threshold) took the block top-k, and at least one was due.
  - Each block top-k call is verified against the plain top-k on the device (`_Bsel`: tie rows, mismatches 0).
- **Checked here:**
  - `py_compile`;
  - every name it imports from tt/ exists (gather_hide.STATS, gather_engine.pick, packed.ChunkDescriptor / Segment,
    packed_device.run_chunk, indexer's hooks, adapter.table_seq);
  - the shipped settings it reads: PACKED_GATHER_ENGINE on, GATHER_ENGINE_MIN_HIST 393216,
    INDEXER_BLOCK_SELECT_MIN_PACKED auto;
  - the gate's collect-only.
- **Not run on the device** (the brief).

## Gate

`GL.4`: the script is non-empty and the test collects: `gate GL.4 --check` PASS (rc 0, 9 s; 1 test collected; 0 device opens).
