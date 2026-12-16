# Request schedules and padded cost

For DJ `554541d6bae` under `models/demos/deepseek_v41_flash_d_p`, use
`DECODER_SKIP=decode`, snapshot windows and a 64-token KV block. Given a
prompt of N tokens and an already admitted cache frontier C, prefill ends
at P = 64 × floor((N − 128) / 64). Decode owns the remaining 128–191
tokens. Start at zero for a miss or C − 128 for a hit. Recompute the
encoder window on replay with carry masked at replay start. Protect
history below C. Write (P − C) / 2 compressed rows at **each** of
L2/8/14 and P − C at L20 per request. Count P − C as useful work.
A hit through P still incurs window replay in this schedule.
See `bringup/serving_contract.md:178–209` and `tt/packed.py:278–315`.

`schedule` assigns distinct slots in input order. For packed calls it
follows `tt/packed.py:GluedChunk.fill`, `split` and `ext`, with
`tt/packed_device.py:as_run_desc` alignment on 32 chips and the eight
segment default in `tt/settings.py`. Place segments back to back in
8,192 rows, rounding each to 256 rows. Split at the last block that
fits. Continue first on the next call, preserving slot and frontier.
For single calls give each segment 5,120 rows. Padding includes internal
rounding and unused capacity. Neither writes history. Each live segment
needs 40 acknowledgements per call (`tt/runners/adapter.py:621–688`).

## Estimate serial service

From the repository root, use the same schedule across placements.

```python
from models.demos.deepseek_v3_d_p.analysis.dsv41.requests import examples
from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario

for name, chunks in examples().items():
    ns = sum(scenario(**chunk.scenario_inputs()).latency_ns for chunk in chunks)
    print(name, ns / 1e6, sum(c.useful for c in chunks) * 1e9 / ns)
```

DJ layout, default rates, no overlap. These are analytical proxies.

| Example and call | Useful | Replay | Padding | Estimated ms |
| --- | ---: | ---: | ---: | ---: |
| 5,002 cold | 4,864 | 0 | 256 | 28.21 |
| Same prompt with 4,096 cached | 768 | 128 | 4,224 | 28.27 |
| Mixed first | 7,680 | 256 | 256 | 38.49 |
| Mixed second | 384 | 128 | 7,680 | 38.58 |

The mixed queue contains (prompt, cached) pairs (5002, 4096), (2304, 0),
(136320, 131072), (2176, 2048). The third request crosses the boundary
at 135808. The second call spends a full batch for 384 new tokens,
so use summed serial latency for this dependent pair.

## Limits

- The timing proxy charges the physical batch once at the deepest segment
  start. Packed calls use four equal 2,048-row lanes because that is the
  geometry supported by [the reference](reference.md). Only all-replay
  calls omit compressors and L20. Masked MoE routing, write suppression,
  actual history traffic, segment-specific acknowledgements and different
  chip groups can change costs in either direction. Do not infer a bound,
  mixed layout feasibility or slot capacity from this proxy. Slot count
  covers at least the proxy lanes and live segments per call. Size real
  slots separately for all resident prompts and their full extents.
- Assume sufficient storage without last-chunk pullback. Reject prompts
  without a prefill block, 64-token hits with unclear replay admission,
  unaligned hits and frontiers beyond P. No arrival policy, slot eviction,
  external scheduler validation, decode execution or device timings.
- Host cross-check against the pinned CPU descriptor used 100 seeded
  queues of 1–13 resumed requests. Segment ranges and extents, valid
  counts and writable counts matched. This checks scheduling after cache
  admission. It does not validate timing or a deployed engine.
