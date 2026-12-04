# PF.3: the single serving entry reads the chunk's ids back once (PK.1 fix 7)

OWNER 2026-12-03, perf. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed switches, one
model load on the resident runner. Switch: `SINGLE_IDS_READBACK` (tt/settings.py): `once` (default, the change) /
`per_row` (the readback before PF.3). The switch is read per call.

## What was slow

`DS41PrefillRuntime._host_ids` (tt/runners/adapter.py) is the single serving entry's readback of the engine input.
It runs before `begin_chunk` starts the engram job. It made one blocking `ttnn.to_torch` per SP row of mesh column 0
(8 on the 8x4), so it paid 8 host-device round trips in series. PK.1 measured 2.0-3.7 ms there. The packed path's
`packed_device.ids_from_input` already reads the rows with one wait (PACKED_HOST_FAST, PB.3K).

The engine's previous-token window (`prev_token_ids`, serving_contract.md: PREFILL_TOKEN_WINDOW=3) cannot replace
the readback. It holds the 3 ids before the chunk, while the engram hash needs the chunk's own ids.

## What changed

- `tt/runners/adapter.py::_host_ids`, under `SINGLE_IDS_READBACK=once`: the SP rows' reads are enqueued back to back
  with `ttnn.from_device(..., blocking=r == sp - 1)`. The last read blocks; the queue completes the reads in order, so
  every earlier one has landed when it returns. Then the rows are converted on the host. The un-shuffle with the
  load-time server order and the PAD tail are as before. `per_row` keeps the old loop.
- `tt/settings.py`: the new `SINGLE_IDS_READBACK` Setting, default `once`.
- `bringup/hooks.py`: the switch is listed in `batch_call_settings` and refreshed in `batch_call_apply`'s snapshot
  (DS41-314), so both A/B sides share one load.
- Host-only. No device op is added, removed or changed. No program, allocation or per-chunk value changes (rule 20:
  the chunk's start and end feed only the host un-shuffle, as before). The ids are the same bytes.
- Probe: `tests/perf/test_pf3_ids_readback.py`. It runs on the held model's serving runtime, with no forward and no
  KV cache. At each position it builds the engine input with a padded tail and checks that both sides' ids are equal
  and equal to the input. It then times the readback alone, 30 times per side, alternating sides.

## The changed step, before / after

There is no device-side change. Readback alone, idle device (probe, median of 30 runs, ms):

| position | per_row | once | saved |
|---|---|---|---|
| 51,200 | 1.698 | 0.622 | -1.08 |
| 1,024,000 | 1.532 | 0.580 | -0.95 |

The readback does not depend on the kind (steady or resumed): it is the same read of the same input. Both sides' ids
were identical at both positions.

## Serving-entry chunk, steady and resumed (PK.1 probe, single_slot = runtime._run over slot 0, one load)

Settings: `PK1_CASES=single_slot PK1_KINDS=steady,resumed PK1_POS=51200,1024000 PK1_WALLS=11 PK1_RUNS=1`, with
`PK1_SIDES=per_row:...=per_row,once:...=once`. The base side runs the default (`once`), so `once` has two
measurements. Each measurement is the median of 11 walls; device is the slowest chip's real-time sum.

| position | kind | device per_row | device once / base | wall per_row | wall once / base | wall once pooled (22) | delta |
|---|---|---|---|---|---|---|---|
| 51,200 | steady | 78.73 | 78.69 / 80.19 | 94.0 | 93.9 / 90.0 | 92.2 | -1.8 |
| 51,200 | resumed | 80.02 | 79.93 / 79.97 | 92.8 | 91.9 / 94.8 | 93.1 | +0.3 |
| 1,024,000 | steady | 100.25 | 99.94 / 99.97 | 118.3 | 115.3 / 113.0 | 113.8 | -4.5 |
| 1,024,000 | resumed | 101.37 | 101.27 / 101.78 | 118.1 | 118.6 / 116.5 | 118.5 | +0.5 |

Device time is unchanged within noise, as expected. The wall spread within a side is 4-39 ms, much larger than the
~1 ms the readback saves (the pooled deltas, -4.5..+0.5 ms, are noise around it). The saving is the probe's ~1 ms
of host before the engram job, a single chunk. It is below the brief's 1.5-3 ms estimate. PK.1's 2.0-3.7 ms included
the first read's wait for the device's backlog, which `once` still pays. Only the 7 later round trips go.

## A/B table

The orchestrator measures the A/B (timing) from this gate with `SINGLE_IDS_READBACK` set explicitly on both sides
(`once` on, `per_row` off). `measure --task PF.3 --part test` (the change-on side): test_no_rebuild rc 0,
test_skip_positions rc 0, no failed check.

## Re-run

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192
        DS41_DECODER_SKIP=decode PF3_POS=51200,1024000 scripts/run_safe_pytest.sh --run-all --no-precompile
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf3_ids_readback.py"
    <the gate's packed env> PK1_POS=51200,1024000 PK1_CASES=single_slot PK1_KINDS=steady,resumed PK1_RUNS=1
        PK1_WALLS=11 PK1_CPROF=none PK1_OUT=<json>
        PK1_SIDES=per_row:SINGLE_IDS_READBACK=per_row@single_slot,once:SINGLE_IDS_READBACK=once@single_slot
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk1_single_vs_packed.py
