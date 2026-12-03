# PF.0: the single-path ladder measures the serving entry

OWNER 2026-12-03 (PK.1 fix 8). Test change only (tests/test_skip_positions.py), no model code.

## What changed

`SKIP_ENTRY` picks the single path that runs the ladder's chunks:

- **served** (the default): `runtime.prefill_chunk(engine input, kv, slot 0, p, p + chunk, global_write_start)` of the
  adapter's runtime over the loaded model.
  - The slot's state is bound to the engine's KV cache. Its capacity is a real slot's: the deployment context in
    whole chunks, 1,048,576 at chunk 8192.
  - The wall includes the entry's ids readback (`_host_ids`), note_tokens, reorder_ids and the served-slot writes.
  - The engine's H2D payload is made before the clock (`server_rules.server_payload` -> `caches.payload_tensor`, as
    PB.9C). There is no D2H ack; the serving column adds it.
  - Metrics keep their names: `steady_*` / `resumed_*`.
- **private**: the ladder as it was before PF.0, kept for continuity. It runs begin_chunk + embed + layer over a
  private `model.new_state(p + chunk)`. Its metrics carry a `_private` suffix (`steady_wall_ms_p<p>_private`, ...;
  `_tagentic_cc` follows under BRINGUP_POS_TOKENS).
- **both**: at each point, served then private, in one process and one model load (one unit).
  - It also records `skip_entry_diff`: served minus private, per point and kind.

PB.9C's serving column (prefill_chunk with the D2H ack, steady) is unchanged. `serving_extra_ms` is now measured over
the first entry's steady wall: with served, that is the ack's cost.

## Gate run (PF.0 --check, galaxy_8x4, chunk 8192, PL.3's packed switches, DECODER_SKIP=decode, agentic_cc)

Wall is the median of 10 timed chunks after warm-up, with program-cache misses refused. Device is the slowest chip's
summed program time in one real-time-profiled run. Host = wall - device. The history is unwritten (PK.1's "unwritten"
conditions): only the real previous chunk was written. ms.

| point | kind | served wall (spread) | served device | served host | private wall (spread) | private device | private host | d wall | d device |
|---|---|---|---|---|---|---|---|---|---|
| 51200 | steady | 93.4 (15.5) | 80.32 | 13.1 | 89.4 (15.0) | 78.36 | 11.0 | +4.0 | +1.96 |
| 51200 | resumed | 93.7 (23.6) | 81.62 | 12.1 | 90.5 (3.4) | 79.86 | 10.6 | +3.2 | +1.76 |
| 1024000 | steady | 119.2 (5.7) | 104.51 | 14.7 | 111.6 (6.3) | 101.44 | 10.2 | +7.6 | +3.07 |
| 1024000 | resumed | 122.9 (33.3) | 106.06 | 16.8 | 114.0 (6.2) | 102.25 | 11.8 | +8.9 | +3.81 |

tok/s, served (private): 87,709 (91,633), 86,062 (89,105), 68,725 (73,405), 65,614 (70,737). Resumed counts the 8064
new rows.

The serving column (with the D2H ack, steady, 5 runs): 95.5 ms at 51200 (+2.1 over served steady) and 117.2 ms at
1024000 (-2.0). Both are within the served walls' spread, so the ack's cost is not resolved here.

Determinism: max abs diff 0. Every profiled run built 0 new programs.

## Against PK.1 (results/PK.1_report.md section 1, unwritten history)

PF.0 served is compared with PK.1 single_slot (runtime._run over slot 0, acks=False). PF.0 private is compared with PK.1
single_priv.

| point | kind | served wall / device | PK.1 single_slot | d | private wall / device | PK.1 single_priv | d |
|---|---|---|---|---|---|---|---|
| 51200 | steady | 93.4 / 80.32 | 93.3 / 80.21 | +0.1 / +0.11 | 89.4 / 78.36 | 88.2 / 78.34 | +1.2 / +0.02 |
| 51200 | resumed | 93.7 / 81.62 | 95.9 / 81.44 | -2.2 / +0.18 | 90.5 / 79.86 | 90.9 / 79.71 | -0.4 / +0.15 |
| 1024000 | steady | 119.2 / 104.51 | 118.0 / 103.31 | +1.2 / +1.20 | 111.6 / 101.44 | 111.2 / 99.81 | +0.4 / +1.63 |
| 1024000 | resumed | 122.9 / 106.06 | 121.1 / 104.52 | +1.8 / +1.54 | 114.0 / 102.25 | 111.5 / 101.45 | +2.5 / +0.80 |

Served minus private, PF.0 vs PK.1 (a):

| point | kind | PF.0 wall / device | PK.1 wall / device |
|---|---|---|---|
| 51200 | steady | +4.0 / +1.96 | +5.1 / +1.86 |
| 51200 | resumed | +3.2 / +1.76 | +5.0 / +1.73 |
| 1024000 | steady | +7.6 / +3.07 | +6.8 / +3.50 |
| 1024000 | resumed | +8.9 / +3.81 | +9.6 / +3.07 |

- PF.0 reproduces PK.1. Both entries are within ~2.5 ms wall and ~1.6 ms device of PK.1's numbers. The device sums at
  1M are 0.8-1.6 ms higher on both entries; one profiled run per kind here, against PK.1's median of 3.
- Served minus private stays as PK.1 found it: +1.8..3.8 ms device and +3..9 ms wall. Fixing it is DS41-481 /
  DS41-482's work (the slot-capacity history buffer in sparse_sdpa, the entry's per-SP-row readback), not this step's.
- From PF.0 on, the single ladder's `steady_*` / `resumed_*` numbers are the served chunk. They are higher than every
  earlier single-ladder number by the amounts above. To compare with a single-ladder result recorded before PF.0, use
  the `_private` metrics.

## Re-run

    PYTHONPATH=$PWD python -m models.demos.common.bringup gate PF.0 \
        --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
    # or: <the gate env> SKIP_ENTRY=served|private|both SKIP_POS=... scripts/run_safe_pytest.sh --run-all \
    #     --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_skip_positions.py (through the resident runner)
