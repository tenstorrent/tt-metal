# Cascade vLLM checks

Launch from the tt-metal root. The job runner exports the committed model before opening the mesh.
The scheduler smoke uses a seeded host recurrence with a separate model name. Its tokens do not measure Cascade.

```sh
python_env/bin/python -m models.autoports.nemotron_cascade.serving.check
python models/autoports/nemotron_cascade/job.py --timeout 600 --idle 240 -- bash @/serving/smoke.sh
python models/autoports/nemotron_cascade/job.py --timeout 43200 --idle 600 -- bash @/serving/serve.sh
# In a second terminal once the Cascade server is ready
export CASCADE_API_HOME=$(mktemp -d)
bash models/autoports/nemotron_cascade/serving/api.sh /tmp/cascade-api-results
```

The local endpoint is http://127.0.0.1:8394/v1 and the served name is `nemotron-cascade-3`. The
checkpoint supplies the original template, `nano_v3` reasoning parser and the request-level
`enable_thinking` option. The card defaults are preserved, including top_k = -1. The API suite alone
turns thinking off. The job directory contains `sampling_counts.bin`, two little-endian unsigned
64-bit counters (host-sampled and total decode steps). Difference the counters around each run.

The adapter maps scheduler slots to physical recurrent slots. A new prompt at position zero resets
a slot, a continuing prompt must match its current length, and a full remap preserves omitted
requests even in a one-row bucket. Prefix caching stays disabled while only attention pages can be
restored. The initial interface runs synchronously with host sampling until trace and device
sampling are available.

## Journal (UTC)

* 2026-12-26 01:40:37 to 01:42:15, setup and API collection. Estimated 0.1 agent-hours, actual
  0.027. Collected 22 tests from tt-inference-server main b823d3c0b83b8836fdeed6e8a475a9fd9bdf9b5f
  in an isolated venv. The default prompt for `Test` had 16 tokens ending in 12, disabling thinking
  appended 13. The original template was unchanged.
* 01:42:15, adapter implementation and scheduler checks, estimate 0.3 agent-hours. Avoiding per-request
  physical state copies saves at most the transfer of 23 × 16 × 64 × 128 × 4 bytes per user per chip
  for fp32 SSM state, or 23.6 microseconds at peak for one read and write. The decision is necessary
  for slot ownership independently of the time saved. No speedup claimed.
* 01:46:26, initial adapter and scheduler smoke complete, actual 0.070 agent-hours. Commit
  05da1b3d4e9, 43.0 s including startup and teardown. Plugin 2162f95499e706c55487e6d76afaea5e5d2263cd
  applied the class override in both processes and opened a 1×4 mesh with FABRIC_1D. The engine
  planned 1,050,624 KV tokens. All 115 generated IDs across ten simultaneous requests matched the
  stand-in recurrence, including a 4,200-token prompt crossing the 4,096 chunk boundary.
  15/15 decode steps sampled on host. The engine clamped the card's max_logprobs of 32 to 20,
  so the launcher explicitly sets 20. This was an HTTP scheduling check using host computation.
* 01:46:29, measurement and corruption probes, estimate 0.15 agent-hours.
