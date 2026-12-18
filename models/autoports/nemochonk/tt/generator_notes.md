# Generator validation

Started 2026-12-18 01:47 UTC. Estimate 1.0 agent hour for orchestration and
CPU contract tests, 0.5 for integration on the queue. TT interfaces and
cache policy are in README.md. The device runtime is loaded only for a
real TT instance. The injected runtime and model used by CPU tests do
not open boards. For steady sampling the control budget is two CQ0 trace
submissions followed by a nonblocking read of one 128-byte token page and
one completion event. The page table costs up to 2 MiB at 16×1M and is
uploaded on reload commands only. Compare the traced device time against
serving step time after the model is integrated.

## 02:00 UTC

Seven CPU generator and adapter tests passed, including stale host values,
page-only updates, delayed reads, absolute and mixed prefill, dormant
sampler remapping, partial capacity and slot reuse. Elapsed 0.22 agent h,
including the queue and HTTP probe preparation.

The first endpoint-only device test, 0082d07c36, failed during warmup with
a 22,976-byte L1 overlap. Sharing the largest residual and readout buffers
between sequential buckets fixed the overlap. The recheck at 91b69863d6
(.work/1797559138-91b69863d6/output.log) ran B1, B4, B8 and B16 in one
process. Both async reads returned the expected seeded tokens, including
the submission following a page-only refresh. The all-rank checks found
the expected position after two device samples and the host fallback
returned the full vocabulary. These measurements use real endpoint kernels
and omit the transformer layers. Prefill and teacher runtimes now skip the
unused sampler allocation.

## Full engine checks

Run from tt-metal through the device-job owner only. The snapshot writes
direct.json, served.json and model-stats.jsonl. Set the cache argument to
the existing packed-weight directory. Without --direct it runs the HTTP
checks alone. To reuse an existing direct.json pass its absolute path with
--compare. The direct and served workers run sequentially.

```
M="$PWD/models/autoports/nemochonk"
python -m models.autoports.nemochonk.job --timeout 3600 --stall 300 serving.check_model "$M/reference/_local/short" --cache "$M/.work/cache" --direct
```

By default use one row, 32-token chunks and 4K context. Check the first
greedy token against FP32 after 31, 32, 33, 65, 129 prompt tokens, repeat
generation, and resume from the middle of the generated text via cold
prefill. Check repeatability for a 61-bit seed with top-k 16 and with
full-vocabulary min-p. Inspect the host sampling and page-only counts.
Increasing --users adds staggered greedy comparisons against solo runs.
The HTTP probe itself passed a CPU harness with synthetic replies. Actual
server results require the full-model device job. This is an initial smoke
probe and does not replace the long-context, API or task evaluations.

## 02:12 UTC

At 0af0159a35 the direct model probe passed, but vLLM rejected 32-token
chunks at its default 128-token scheduling alignment. Explicit zero
alignment matches the model's unrestricted chunk boundaries. At
ca10b2e98d the allocation tracker found four live buffers after prefill
capture. Capturing prefill after the eager decode warmup fixed the issue.

The B1 HTTP smoke test at 0c66a4e20d passed with --chunk 32 and the
direct.json above. All five first tokens matched FP32 and all 60 greedy
completion tokens matched the direct run. Repeats and a cold prefill
continuation at length 37 matched. Seeded top-k and min-p runs repeated
exactly. Of 115 decode calls, 84 reused resident inputs and 4 uploaded
only the page table. The host sampled 22 calls (19.13%). The server
handled eight resumed prefill rows and exited cleanly. See
.work/1797559849-0c66a4e20d/output.log. Longer contexts, concurrent
users and API and task suites still need their respective probes.
