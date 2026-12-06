# MS.1: the ladder's back-to-back timing (IV.1 fix 1)

Test harness only (`tests/packed/ladder_common.py`, `tests/packed/test_packed_walls.py`, `tests/test_skip_positions.py`). No model change.

## What changed
- `time_b2b`: B2B_RUNS = 21 timed runs, up from WALL_RUNS = 10. The synced walls (`time_kind`) keep WALL_RUNS.
- Beside every back-to-back median, two new metrics:
  - `<cell>_wall_ms_q25_p<h>`: the lower quartile.
  - `<cell>_stall_rate_p<h>`: the share of runs above q25 + 5 ms (`STALL_MS`).
  - Cells: `ladder_<path>_b2b`, `ladder_<path>_steady` (the same runs), `ladder_<path>_resumed_b2b`, and the single path's `b2b` and `resumed_b2b`.
- Resumed share, new method:
  - Each timed run first times its N rounds [steady of one set, resumed of the other] (the pair).
  - Then, behind its own sync and clock, it times N more rounds that continue both chains with steady chunks only. The run's own steady chunk is that wall / 2N.
  - share = the median over runs of (pair - that run's steady). It is no longer the difference of two medians.
- New resumed metrics:
  - `_wall_ms_runs`: the per-run shares.
  - `_wall_ms_q25`: the shares' lower quartile.
  - `_pair_wall_ms_q25`.
  - `_stall_rate`: taken from the pair runs.
  - `_steady_wall_ms`, `_steady_wall_ms_runs`, `_steady_stall_rate`: the in-run steady chunk.
- The chains need 2N chunks, so the resumed base is `b2b_base(h, longest, 2N, capacity)`. That base equals h at every rung below the capacity. The text and ids are extended to match.
- Every existing metric name is kept. `resumed_b2b_wall_ms` / `_tok_s` keep their meaning (the resumed chunk's share); only their estimator changed.

## Gate
`gate MS.1 --check`: PASS (determinism 0, every stall rate >= 0, every resumed tok/s > 0).

## Repeatability: the same code, three back-to-back ladder runs (131072)
- Run 1 is the gate's run, in a fresh process. Runs 2 and 3 were resident submits on the held model.
- Each cell shows run 1 / run 2 / run 3, in ms.

| cell | median | q25 | stall rate |
|---|---|---|---|
| 4x2k steady b2b | 89.6 / 89.6 / 90.1 | 89.5 / 89.3 / 89.5 | 0.19 / 0.048 / 0.143 |
| 8x1k steady b2b | 90.2 / 91.7 / 91.8 | 90.0 / 91.1 / 91.5 | 0.095 / 0.0 / 0.143 |
| 4x2k resumed pair | 179.3 / 182.2 / 184.0 | 177.8 / 177.4 / 177.3 | 0.381 / 0.476 / 0.524 |
| 4x2k resumed share | 87.7 / 90.0 / 91.6 | 85.9 / 87.4 / 84.9 | (in-run steady 0.095 / 0.238 / 0.143) |
| 8x1k resumed pair | 183.0 / 188.2 / 183.2 | 181.4 / 181.7 / 180.5 | 0.381 / 0.524 / 0.429 |
| 8x1k resumed share | 89.9 / 94.4 / 92.2 | 88.0 / 90.1 / 89.6 | (in-run steady 0.143 / 0.048 / 0.143) |

Single path, gate run only (p131072): steady b2b 88.0 ms (q25 87.5, stall rate 0.19). Resumed pair 187.5 ms (q25 180.1, stall rate 0.524); share 99.1 ms (q25 89.6).

## Verdict on "agree within 1 % on the median": NOT met for every cell
- **Within 1 %:** 4x2k steady b2b (max 0.6 %).
- **8x1k steady:** run 1 is 1.6 % below runs 2 and 3, which agree within 0.1 %. The whole distribution moved, q25 included, so this is not the stall cluster. Run 1 was the first after the model load.
- **Resumed pairs:** the medians differ by up to 2.6 % (4x2k) and 2.8 % (8x1k). Their q25 agree within 0.3 % and 0.7 %.
  - Cause: 38-52 % of pair runs stall. Each pair run is 6 chunks (~540 ms), twice a steady run's window, so it catches more of DS41-527's host CPU windows.
  - With a stall rate near 50 %, the median falls on the edge of the stall cluster. 21 runs do not fix that (DS41-531).
- **Resumed shares:** they inherit this. A stall in the pair phase but not in the steady phase adds the whole stall to that run's difference.
- **Options, owner's choice; not done here:**
  - Headline the q25 for the b2b cells.
  - Shorten the pair window (e.g. N = 2 rounds).
  - Fix DS41-527 / DS41-526 (the stalls themselves).

## Re-run
```
PYTHONPATH=$PWD python -m models.demos.common.bringup gate MS.1 --spec $BRINGUP_SPEC --check
```
Repeat (held model): `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task MS.1 --results <dir> --cmd "<the MS.1#test_packed_walls command>"`.
