# DT.1 (perf 1): the gather engine's table derived on the device (GATHER_TABLE_SOURCE)

OWNER 2026-12-04 serving rule: no host-side per-chunk derivation of tables, indices or masks. Before this change the
gather engine's piece table was rebuilt in Python every chunk where the engine runs (single path >= 917504, packed
path >= 393216) and written to the device. Switch: `GATHER_TABLE_SOURCE` (device = this change, the default; host = the
old path), call-time.

## What changed

- **Op** `ttnn.bringup.ds41.gather_engine`, new kind 2, DERIVE (kernel `device/kernels/engine_derive.cpp`; native
  C++; ENGINE and SIGNAL unchanged).
  - One core a chip, one program for the whole mesh.
  - io `[table, template, (chunk header)]`, values `[header byte offset, start]`: runtime args only.
  - It copies the template's table rows. For each derived entry it computes `[lo, hi)` from the entry's segment
    start: header word `2 + 4 seg` (actual_start), or the start value when there is no header.
  - It clears entries with `hi <= lo`, recomputes the piece's `[a, b)`, and writes the table with zeroed progress pages.
- **Model** (`tt/gather_engine.py`):
  - `Engine.dpiece`: a piece's static key; no words are built.
  - `Engine.template`: one device template per plan shape, kept in an LRU of 64. It holds the static rows built by
    `piece` with placeholder ranges, plus one descriptor page per piece.
  - `Engine.write_table_derived`: one DERIVE launch per chunk.
  - `CHECK`: a diagnostic that reads the table back from every chip and compares it with the host table.
- **Single path** (`tt/single_gather.SingleEngine`): entry `[0, (start // chunk) (stripe // ratio))`. The start is a
  launch value: the single path has no chunk header on the device, and its other per-chunk values are runtime args
  too (POS_DYNAMIC).
- **Packed path** (`tt/gather_hide.Hide._e_init`): each piece's entry ranges come from its segment's actual_start in
  the glued chunk header (`tt/glued_derive.Derive.hdr`: the engine input's tail):
  - keys: `[0, ((start // geo.chunk) (geo.w // ratio) >> 5) band)`
  - history: `[0, (start // chunk) M)`
  - tails: `[(start // chunk) M, ceil((start + chunk) / chunk) M)`

  The entry-to-segment map is `OwnedGroup.lanes` (new) and `keys.segs[e].lane`.

## What stays on the host, and why (the brief's "minimum on the host")

These values decide which programs the host enqueues, so they stay on the host:
- which pieces exist (`max(h) > 0`, `max(top) > 0`);
- the region-launch estimates (GATHER_ENGINE_SKIP=est);
- the key finish's predicted rows;
- the tails' `(h, local rows)`.

Each is a few ints per source, computed from the descriptor the host already holds; none is a table. Making these
choices on the device would need a different program per chunk, or device-side dispatch.

GH.1's plan below GATHER_ENGINE_MIN_HIST is unchanged. Its pieces are separate owned-send launches: their count and
order are the op sequence, and their row ranges are already runtime args of each launch.

## Bytes

- **Op level** (`tests/test_gather_table_derive.py`, mesh only):
  - 24 random tables (plan shapes of 1-16 pieces and 1-8 entries; single, header inline at a byte offset, and header
    alone; starts of 0, below one chunk, exact chunk multiples, and up to ~1M).
  - Every table equals the host's `write_table` bytes on all 32 chips.
  - 0 program builds after each kind's first launch.
- **Model level** (`tests/perf/test_dt1_table.py`, held model, the served single entry and packed GluedChunks):
  - One chunk per cell with CHECK on: the derived table equals the host-built table of the same chunk on all 32 chips,
    in 5 of 5 cells (single 1,024,000 and 917,504; 8x1k 524,288 and 393,216; 4x1792s 1,024,000).
  - 0 builds after warm-up.
- **Served caches**: the gate's deep sweep and fast tier run with the change on (results of the gate).

## Host and wall a chunk (test_dt1_table.py, 6 ABBA pairs a cell, medians, ms)

| cell | table host | table device | engine init host | engine init device | wall host | wall device |
|---|---|---|---|---|---|---|
| single 1,024,000 | 0.149 | 0.049 | 0.381 | 0.200 | 113.25 | 110.65 |
| single 917,504 | 0.153 | 0.051 | 0.422 | 0.202 | 114.96 | 112.65 |
| 8x1k 524,288 | 0.282 | 0.066 | 0.825 | 0.426 | 103.98 | 106.86 |
| 4x1792s 1,024,000 | 0.279 | 0.068 | 0.756 | 0.364 | 115.51 | 115.15 |
| 8x1k 393,216 | 0.278 | 0.069 | 0.823 | 0.425 | 101.05 | 100.64 |

- "Engine init" is the engine's whole chunk-start host work: the plan, the table and, on the single path, the first
  pack. It is the brief's "host" number.
  - single: -0.18..-0.22 ms a chunk.
  - packed: -0.39..-0.40 ms a chunk.
  - Both are inside the expected -0.3..-0.5 ms, with the single path at the low end: its table was already staged by
    GE.2.
- Walls are within noise:
  - The 8x1k 524k device side had one outlier run, 124 ms. Its table took 1.1 ms, likely a template miss: PK2.Cell
    rotates lanes every chunk, and each chip-to-segment map is its own template (DS41-501).
  - Without that run the medians are equal.
- Device cost: one one-core program per chunk replaces a host-to-device write of the same 8 KB.

## Rules

- **Rule 20**: per-chunk values are each entry's row range (derived on the device from the header's actual_start) and,
  on the single path, the start (a runtime arg). No program key holds a per-chunk value: the key is the plan hash
  plus the io page sizes, and the header page is fixed per load. A new layout costs a template write, not a program
  build (test_no_rebuild: rc 0, strict packed).
- **Rule 18**: data movement only, on one core. No matmul cores.
- **Rule 21**: native C++.
- The MoE is not touched.

## Gate (change on, `measure --task DT.1 --part test`)

All rc 0: test_no_rebuild, test_packed_walls (1x8k, 4x2k, 8x1k), test_skip_positions. `measure --task DT.1`: rc 0
(reused). `gate DT.1 --check`: PASS, 163 metrics ok (determinism_max_abs_diff 0, no_rebuild, every ladder rung,
chunk8192 reference, packed fast tier and deep sweep: the served caches with the change on). Fork regression of the
unchanged kinds (tests/packed/test_gather_engine_op.py, tests/test_single_gather_op.py): 2 passed.

## Re-run

- Op bytes:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gather_table_derive.py"`
- Model bytes and host A/B: the same submit with the gate's env, `DS41_PACKED=off`, and
  `models/demos/deepseek_v41_flash_d_p/tests/perf/test_dt1_table.py` (options DT1_CELLS, DT1_RUNS; output
  /scratch/$USER/dt1/table.json).
