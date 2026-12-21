# DeepSeek V4.1 Flash on a single Galaxy

Use `manifests/flash41_sc1.json` with the shared prefill runner. The socket
receives eight groups of 640 token IDs per chunk replicated across four columns. Flash
redistributes those IDs into 160 rows on each of 32 chips. The manifest
selects two slots, a 61,440-token window and traced execution. Environment
settings override manifest defaults.

On a reserved Blackhole Galaxy with the tt-metal environment active, set
`PREFILL_HF_MODEL` to the local Flash 1017 checkpoint and
`PREFILL_TTNN_CACHE` to its prepared cache. The existing `SC1_CACHE`
override takes precedence. Run this host check from the repository root
before device work.

```bash
export HF_HUB_OFFLINE=1 TT_METAL_HOME="$PWD" PYTHONPATH="$PWD"
export PREFILL_MANIFEST="$PWD/models/demos/deepseek_v3_d_p/tt/runners/manifests/flash41_sc1.json"
export DSV41_HF="$PREFILL_HF_MODEL" SC1_CACHE="${SC1_CACHE:-$PREFILL_TTNN_CACHE}"
python models/demos/deepseek_v3_d_p/tests/flash41/prepare.py --cache-only
```

The shared entrypoint is `python -m models.demos.common.prefill.runners.prefill_runner`.
Use the same environment in a producer process, with `PREFILL_TRACE_DIR`
pointing to a directory containing `metadata.json` with 56,320 token IDs.
Run `python -m models.demos.common.prefill.runners.prefill_producer --manifest "$PREFILL_MANIFEST"`.
The producer drains host acknowledgements. In traced mode the runner
synchronizes the entire replay and commits the slot before emitting all 40
host callbacks. In single-chunk eager mode it acknowledges layers 0–19 as their
complete blocks publish and 20–39 after the terminal KV projection publishes.
Decode replays the last incomplete 64-token block. A continuation can start
at a retained 32-token boundary. Starting at zero replaces that slot’s prefix.

The opt-in SC1 isolation job compares the shared H2D request loop with
direct traced and eager calls using both slots, host completions and native
record digests. It uses an in-process producer and collects callbacks
directly, so it does not exercise the separate producer connection or host
acknowledgement router. Use the Flash regression job for golden comparisons. The
generic MLA KV checker does not decode these five record sets.

## Two chunks per forward

The manifest defaults to one 5,120-token text chunk. Set
`PREFILL_FORWARD_TOKENS_BUDGET=10240` for both runner and producer to pack
two chunks. They may continue distinct slots at different 32-token boundaries
or consecutive chunks of the same slot. The last chunk of each slot may be
partial. Host callbacks for packed forwards arrive after both chunks commit,
one callback per real chunk on each logical layer.

Each input group carries two 640-token segments. A single trace replay
processes them in order on the same 160-row stage. A forward with an empty
tail uses a separate trace containing only the first segment. Both captures
consume trace memory. The runner logs their sizes per chip. The packed SC1
test (Blaze selection `flash41_sc1_packed`) compares every forward against direct single-chunk calls, including
reversed slots and an empty tail, with two 1,049,600-token slots allocated.

Live KV migration, multi-stage pipelines, media and speculative decoding are outside
this path. Keep migration and the generic MLA output checker disabled.

## Probe performance

Run `models/demos/deepseek_v3_d_p/tests/flash41/run_sc1.sh probes trace RESULT_DIR`
from the repository root, replacing `trace` with `eager` for
the eager leg. Local calibration validates 204 completed chunks, all six
positive finite throughput probes and time from first submission to first
full chunk completion (TTFS). The CI wrapper also requires a power-specific
`flash41/sc1_trace` or `flash41/sc1_eager` baseline in the shared
`perf_baselines.json`. It gates `throughput_tok_s` at @1020k and
`ttfs_ms` at @5k in both directions. TTFS measures prefill retirement.
It does not measure the first generated token. Short timing runs check
both available probes and TTFS without using long-prompt targets.
