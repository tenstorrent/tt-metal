Kernel cuts for the gap table (#872, 16:22 PST 11-27; 10 s 1344x768 10Eros-Max, Sol, 4x8)

Calls: 50 sparse calls a step, 400 a clip at 8 forwards (the model has 50 layers, `transformer_minimax_h3.py:215`; #773 counted 400 sparse calls a gen). #840's x48 / x384 was 4% low.

| cut | ms a call | ms a sparse step (x50) | s a 10 s clip (x400) | measured or estimated |
|---|---|---|---|---|
| A: main's #66705 on ltx-rt (#871 lands it) | 1.43 | 72 | 0.57 | measured a call (#840: 13.21 against 11.78 ms); step and clip by multiplication |
| A2: row-max cut | 0.17 | 9 | 0.07 | measured a call (#840: 11.78 against 11.61 ms); step and clip by multiplication |
| Mask reuse as #773 tested it (host pre-pass skipped on 7 of 8 forwards) | 0 | 0 at 10 s (13 at 6 s) | 0 | measured (#773). It cannot touch the op's 2.34 ms mask pass: that is the op's own planning and runs on every call |
| Plan cache inside the op (needs held masks; quality not shown) | up to 1.52 (unit tables 1.13 + step plan 0.39) | up to 76 | up to 0.53 (350 reuse calls) | estimated ceiling from measured profile parts; the 1.13 may only move into the K/Q wait |
| C: member tables built once a call | up to 0.77 | up to 39 | up to 0.31 | estimated ceiling (measured part); no held mask needed; #874 sizes it |
| D, K/Q part: overlap the K/Q wait with compute (home rows first) | up to 0.72 | up to 36 | up to 0.29 | estimated ceiling (real mask 0.97 against random mask 0.25 ms); #873 measures it |
| D, pre-pass part: the swap's extra wait for the unit table | up to 0.69 | up to 35 | up to 0.28 | estimated; the same time as inside the plan cache's 1.13: count it once |
| B: even out cores and chips | up to 1.68 (1.05 + 0.63) | up to 84 | up to 0.67 | estimated ceiling; overlaps D; #874 sizes it |
| E: first stage of each step | up to 1.81 | up to 91 | up to 0.72 | #840's estimate, not rechecked here |
| F: do not stream unused K/V pieces | up to 0.25 | up to 12 | up to 0.10 | estimated ceiling (measured part) |

- Measured and landing: A + A2 = 1.60 ms a call = 80 ms a step = 0.64 s a clip (13.15 to about 12.5 s).
- Estimated ceilings that can add: plan cache 1.52 + C 0.77 + D's K/Q part 0.72 = 3.01 ms a call = 150 ms a step = 1.13 s a clip (about 11.4 s). B and E are not added: they overlap D and are not sized.
- 1.55x a sparse step needs 197 ms (1414 to 1217): A + A2 leave 117 ms; all three ceilings in full would reach about 1184 ms (1.59x).
- The parts are from the profile of main without the row-max cut (ce7d111b5cdd, 11.78 ms a call unprofiled, profiler 0.27 ms). ltx-rt totals: mask pass 2.34, sync waits 2.92 ms.
- These kernel cuts end near 11.4 s against NVIDIA's 3.7 s. The rest is outside the sparse op: about 750 ms a step outside the op (6 s a clip) and the op's compute (7.56 ms a call on ltx-rt = 3.0 s a clip).
