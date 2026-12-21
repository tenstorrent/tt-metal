# DeepSeek-V4.1-Flash prefill (Galaxy 8x4): the tests we run

Every code change is a ledger task; its gate runs a set of test units on the device and commits only when all pass.
A unit that passed on the same code is kept, never re-run. Paths are relative to `models/demos/deepseek_v41_flash_d_p/`
unless they start with `models/demos/common/`.

## 1. The standard gate (every change that touches device programs, served data or numerics)

Units run in two shared processes: the **performance group** on the resident runner (the serving model, layers 0-20,
no model load when the runner already holds it), then the **accuracy group** (one 40-layer model load).

| Category | Test | What it checks | Device time |
|---|---|---|---|
| Accuracy | `models/demos/common/bringup/tests/test_determinism.py` | the same prompts run again in one process (cold, then warm): every chunk's final hidden and every layer's served state bit-identical | ~6 min |
| Accuracy | `tests/packed/test_chunk8192_reference.py` | one request in 8192-token chunks against the CPU golden (56,320 tokens): every layer, the final hidden and top-5, two cases (from position 0; the last chunk after the golden prefix); limits = 2 x the reference's own precision drift | ~2 min |
| Isolation (light) | `tests/packed/test_packed_fast_tier.py` | slot isolation / prompt leakage at chip boundaries on the serving entry: 5 packed chunks, every segment bit-identical to the same request run alone, bystander slots untouched | ~5-6 min |
| Isolation (deep) | `tests/packed/test_packed_deep_sweep.py` | the same contract over many compositions: every order of 8 request kinds (steady, replay, one-chip, split, one-token, acks-only, ...) in rotating slot pools, plus a seeded fuzz of up to 8 segments a chunk | ~32 min |
| Isolation (served) | `tests/packed/test_served_isolation.py` | isolation through both served entries (packed and single) with the engine's device input and the ids readback, on both readback paths | ~3-4 min |
| Isolation (block path) | `tests/packed/test_ix4_block_topk_isolation.py` | the light tier with the long-history block top-k forced on (main's block maxima + two-level top-k), which otherwise engages only above ~196k keys | ~2-3 min |
| Serving rule | `tests/test_no_rebuild.py` | serving never builds a program after warm-up: fresh starts, slots, last chunks and replays, every packing, plus fixed long draws (single 786432 / 1024000 steady + resumed, packed 4x2k with every segment >= 393216) that assert the block top-k and both gather engines ran (ND.1); the chunk's ids uploaded once | ~4-5 min |
| Long-history paths vs golden | `tests/packed/test_long_paths_forced_reference.py` | a packed chunk from the golden (4 requests at 51k) with every long-history path forced on (block top-k, gather engine, long hiding), against the CPU golden within the end-to-end limits; block top-k checked against the plain top-k (only score ties may differ); asserts each forced path ran | ~4-6 min |
| Long-history self-consistency | `tests/packed/test_long_paths_consistency.py` | at real 262k and 1M histories (single request and 4x2k), each long path off and on: every layer output and served cache write byte-identical except where the top-k's scores tie; asserts each forced path ran | ~5-10 min |
| Performance | `tests/packed/test_packed_walls.py` x 4 (1x8k, 4x2k, 4x1792s, 8x1k) | the ladder: steady and resumed (128-row bounded replay) walls back to back, tok/s, device time per section, at real histories 51k / 131k / 262k / 524k / 786k / 1M (the full ladder; a gate may run a subset); counts only with no-rebuild passing | ~4 min each |
| Performance | `tests/test_skip_positions.py` | the serving path (decoder skip) through the served entry at single-request positions up to 1M: steady and resumed walls | ~2 min |
| Performance (5k ladder) | `tests/test_skip_positions.py` at `BRINGUP_CHUNK=5120`, `SKIP_ENTRY=both`, `SKIP_POS=51200,131072,139264,262144,524288,786432,1024000` | part of the full ladder: the 5120-chunk serving ladder, one request a chunk, steady and resumed walls, tok/s and device time at the 7 points; runs in its own task (one load per chunk) | ~2 min a point |

Every gate also checks **isolation reach**: the isolation units must actually execute every model function the change
touched (a traced check), or the gate fails.

## 2. Sized-down gates (owner rule: size the gate to the change)

- A test-only or host-only change that keeps every output byte identical: its own unit test only.
- A merge of main: first one case (the 8192 golden check + the 4x2k ladder cell at 1M) against the pre-merge records,
  then the standard gate plus the kernel-library sanity group (`tests/pipeline_reorg/ttnn_sanity_tests.yaml`,
  "llk helper library tests", ~1,500 tests on one Blackhole chip, ~50 min).

## 3. Tests from the bring-up itself (run at their step; kept as the record)

| Category | Where | What |
|---|---|---|
| Component tests | `tests/bringup/test_c_*.py` (133) | each block of each layer type (encoder source / reuse, SWA, engram, decoder candidate / re-index / reuse) on the device vs the CPU reference at the same inputs, limits = 2 x the step's noise floor |
| Swap tests | `tests/bringup/test_swap_*.py` | the device step swapped into the CPU reference run, end of the chain compared |
| Ladder rungs | `models/demos/common/bringup/tests/test_ladder.py` | the whole model per rung: 10k with full dumps, the last chunk after the golden prefix, the full 56k target; "Paris" smoke |
| Serving contract | `tests/bringup/contract/` (6) | the KV table layout, cache writes at tt-d-gen's starts, per-layer acks, the runner contract under tt-metal's prefill runner and under tt-d-gen's engine (dsv4-disag settings), and an end-to-end disaggregated smoke |
| Fork tests | each fork's `tests/` under `ttnn/ttnn/bringup/ds41/` | every forked / own op vs a torch reference at the model's call shapes; the full strict run of every fork is a separate end-of-run task, never on every change |
| Box test | `models/demos/common/bringup/tests/test_box.py` | the mesh opens and the fabric works (seconds), after every node reset |

## 4. What is not covered today

- No CPU golden beyond 56,320 tokens (a full-precision CPU reference of this model costs hours per rung; 1M would be
  days). Long contexts are covered by the two long-history tests in section 1 (against the golden at 51k, off vs on at 262k and 1M), the op tests at real 131k / 1M shapes and the
  isolation tests; the 1M ladder and skip-position runs check speed and no-rebuild only.
- Wormhole is not run here (Blackhole Galaxy only).
