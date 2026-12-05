# FIX.50: slot isolation with the gather engine on

OWNER 2026-12-05. With EA.1's switch on (GATHER_ENGINE_ALWAYS=on), test_packed_fast_tier failed slot isolation:
out_mm 12, served 120, max |diff| 8.97, and 1 build. EA.1's code is in the tree (the reproducer). The switch ships
default off.

## Answers

| question | answer |
|---|---|
| Differing tensors | Fast tier chunk 2 only: G[0,2048) lane 0 (history 0), A[8192,10240) lane 1 (history 8192), D[1536,2560) lane 2. A's layer outputs differ from layer 2 on (2, 3, 14, 19 in the captured set; every layer 2-19 when all are captured). Its served window_kv / snapshot differ from layer 3 on (40 records). The wrong tensor is the gathered index-key buffer of sources 2, 8 and 14: on A's chips (8-15), local rows [0, 512) of all 8 owners. |
| Engine piece | The index-key pieces K(s). History H(s) and tails T(s) are correct. |
| Root cause | The engine's piece table was built before the chunk's lanes were bound, so every segment's K entry read lane 0's key buffer (details below). |
| Shipped-path exposure | **Yes**, by the code. The same table code runs whenever the engine takes a packed chunk (longest segment >= 393216 with the switch off). Any lane >= 1 segment with a key history got lane 0's keys for its history rows: the wrong top-k, and another request's keys (leakage). |
| Fix | tt/packed_device.PackedChunk binds the lanes before GluedCall is built. A second fix removes the build (below). |
| Permanent tests | test_packed_fast_tier_engine and test_packed_deep_sweep_engine (below). |

## How it was located

All runs used one load on the resident runner, the gate's packed env and GATHER_ENGINE_ALWAYS=on. The fast tier's
chunks 0-2 ran alone once, then the packed world ran once per variant.

| check | result |
|---|---|
| The device-derived table (DT.1) vs the host-built table, all chips, every chunk (gather_engine.CHECK) | equal: not DT.1 |
| base | 4 output mismatches (A, chunk 2) |
| Keys.finish sends every key row itself | **0** |
| every owned history / tails reader sends [0, local rows) itself | 4 |
| no region skip (GATHER_ENGINE_SKIP) | 4 |
| no lookahead | 4 |
| A's gathered keys after K(2)'s drain vs the senders' key buffers | rows [0, 512) differ on all 8 owners, including the chip's own row, which the home core copies locally |
| K(2) progress per engine core | 0 after the decode region, 1/1 after region ('attn', 1); the drain moved nothing (no race) |
| the table's source word for A's K entry | 2144029376 = key_layer 2 (lane 0's buffer); the decode wrote (2, "lane", 1) = 2302478016 |

## Root cause

- `TtDS41Model.begin_packed` built `PackedChunk`. Its `__init__` builds `GluedCall`, which builds
  `gather_hide.Hide`, whose `_e_init` writes the engine's piece table. Each segment's key buffer was taken from
  `index_keys._BUFFERS[_key(ik)]`, keyed by `ik.key_layer`.
- Only after that did `pk.bind()` set `key_layer = (s, "lane", lane)` for lanes >= 1. Every K entry therefore read
  lane 0's buffer.
- `Keys.finish` trusts the table for rows [0, pred) (`gather_hide._e_keys_ready`) and sends only the rest itself.
- GH.1's plan resolves the buffers at send time, after the bind, so it was correct.
- Why EA.1's 24 A/B cells were byte-identical: every segment of a packed ladder chunk carries the same text, so lane
  0's keys equal every lane's.

## Fixes

- `tt/packed_device.PackedChunk.__init__` calls `self.bind(owned=history_gather.owned_on())` (GluedCall's own PB.HG
  switch) before `GluedCall(self)`.
  - `bind` runs once a chunk; `begin_packed`'s later call is a no-op.
  - The lanes are unbound again if GluedCall raises.
- The build: GATHER_ENGINE_KEYS_EARLY batches the decodes per source. When a source has one segment's decode (one long
  request beside fresh ones), the batch flushed it as the single-target `unpack_fp8_rows` inside the region. The
  warm-up never built that program.
  - Fix: `index_keys.batched(multi=True)` in that path. The flush stays `unpack_fp8_rows_targets`, whose program key
    holds no target count, so it reuses the program the warm-up built for the region.
  - Same bytes: each row decodes on its own.
- Native C++: no op is wrong. The gather engine and unpack ops move the bytes they are given. The bug was the model's
  ordering, so no fork changed.

## Permanent tests

The gate's units run each file with --run-all, so these run next to the default run.

- `tests/packed/test_packed_fast_tier.py::test_packed_fast_tier_engine`: the fast tier with GATHER_ENGINE_ALWAYS=on
  (packed_common.switch, call-time).
- `tests/packed/test_packed_deep_sweep.py::test_packed_deep_sweep_engine`: likewise for the deep sweep.
- Both check the default run's == 0 conditions (outputs, served, acks, bystanders, max |diff|, builds after warm-up)
  and that the engine took chunks (`packed_fast_engine_chunks` / `packed_deep_engine_chunks` > 0).
- The fast tier test fails on the unfixed code: its chunk 2 is the reproducer above.

## Results

Diagnostic after the fix: engine forced on, fast tier chunks 0-4, a fresh process.

| metric | value |
|---|---|
| output mismatches | 0 |
| served mismatches | 0 |
| A's drained keys == senders' buffers, every owner | yes |
| builds after warm-up | 0 |

The gate (`gate FIX.50 --check`): **PASS**. Determinism 0; chunk8192 reference, no_rebuild, the walls (1x8k, 4x2k,
8x1k) and skip_positions all ok.

| tier | GATHER_ENGINE_ALWAYS | segments | outputs | served | acks | bystanders | max diff | builds after warm-up |
|---|---|---|---|---|---|---|---|---|
| fast | off (shipped) | 26 | 0 | 0 | 0 | 0 | 0.0 | 0 |
| fast | on | 26 | 0 | 0 | 0 | 0 | 0.0 | 0 |
| deep | off (shipped) | 484 | 0 | 0 | 0 | 0 | 0.0 | 0 |
| deep | on | 484 | 0 | 0 | 0 | 0 | 0.0 | 0 |
