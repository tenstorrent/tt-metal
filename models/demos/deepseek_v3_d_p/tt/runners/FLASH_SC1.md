# DeepSeek V4.1 Flash on a single Galaxy

Use `manifests/flash41_sc1.json` with the shared prefill runner. The socket
receives eight groups of 640 token IDs per chunk replicated across four columns. Flash
redistributes those IDs into 160 rows on each of 32 chips. The manifest
selects two slots, a 61,440-token window and traced execution. Environment
settings override manifest defaults.

With the tt-metal environment active on the build host, set
`PREFILL_HF_MODEL` to the local Flash 1017 checkpoint and
`PREFILL_TTNN_CACHE` to its prepared cache. The existing `SC1_CACHE`
override takes precedence. Run this host check from the repository root
before device work.

```bash
export HF_HUB_OFFLINE=1 TT_METAL_HOME="$PWD" PYTHONPATH="$PWD"
export PREFILL_MANIFEST="$PWD/models/demos/deepseek_v3_d_p/tt/runners/manifests/flash41_sc1.json"
# Run only on the host. Omit the xargs line to verify an existing cache.
(
    set -e
    export TT_METAL_MOCK_CLUSTER_DESC_PATH="$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml"
    export OMP_NUM_THREADS=6
    tool=models.demos.deepseek_v3_d_p.tt.deepseek_v41.prepare_cache
    seq 0 19 | xargs -P 8 -n 1 python -m "$tool" --pack
    python -m "$tool"
)
```

The command without arguments verifies every cache manifest and its source.
It needs no golden reference. Use `python -m "$tool" --pack` for a sequential
build or `--pack 1 14` to resume specific layers. The parallel example
runs at most eight host workers, one writer per layer. Reduce `-P` to fit
host memory. A routed layer took about 11 GiB of host RAM in a six-thread
build. Engram layers 1 and 14 also pack their embedding tables.

Choose a fresh cache directory for each checkpoint generation. All 20
layers of routed BFP4 tensorbins occupy about 143 GiB in addition to
the Engram tables. To reuse trusted Engram files instead of packing them,
use `--adopt FROM` in place of the parallel command with a new destination.
It checks sampled rows against the checkpoint, symlinks the originals
and builds routed experts from native weights. Keep source and cache files
immutable. Old BF16 expert files are ignored.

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

## SC1 validation

The opt-in Blaze group `flash41_sc1` now uses seven jobs and seven full
stage loads, down from ten jobs and twelve loads. The component job loads
individual components. The packed job, the two serving probes and the two
capacity jobs each load one stage. The comparison job loads two.

The comparison job sets `FLASH_SC1_PRECHECK=1` for both `timing` invocations.
This runs isolation and the same golden checks as `run_sc1.sh regression`
before timing, with no second model load. The trace process first compares the shared H2D
request loop with direct calls. Both trace and eager processes check isolation,
rejected requests and host completions, then restart both slots at zero with
different inputs for the golden regression. Each runs ten deterministic
repetitions. Eager compares both sets of native record digests against trace.
The short timing phase uses two warmups and five samples per mode. TTFS
starts at submission of the first prebuilt payload and ends at its last
layer callback. The 65-minute budget allows for two cold regressions
(about 24 minutes each), isolation and timing. Only the separate long probes
exercise the external producer and acknowledgement router.

Both 30-minute capacity jobs run the five interleaved turns, resumed prompt
and context limit once on one allocation. Each replays its last request to
verify the published records. The limit prompt already contains the fresh
5,120-token chunk and the entire 30-chunk sustained sequence. Its per-chunk
output includes those timings and committed token counts. The serving jobs
keep their separate GLM probe schedule.

Run from the repository root with a new results directory. Use `eager` in
place of `trace` for the other mode.

```bash
bash models/demos/deepseek_v3_d_p/tests/flash41/run_sc1.sh capacity trace NEW_RESULT_DIR
```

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

For one development check from the checkout root, run
`bash models/demos/deepseek_v3_d_p/tests/flash41/run_sc1.sh packed trace NEW_RESULT_DIR`.
It replaces packed padding with valid token IDs, checks decoder snapshot
canaries and compares both users with independently padded eager continuations.
Runner and reference elapsed seconds include their reported decoder and
published record reads. Model preparation is timed separately.

Live KV migration, multi-stage pipelines, media and speculative decoding are outside
this path. Keep migration and the generic MLA output checker disabled.

## Flash KV delivery

Each owner gathers the current 2,560 rounded BF16 rows for publication.
It packs those rows once into 320-byte BFP4 records for private KV storage,
gather and dispatch. Both delivery paths keep the window and index keys
in BF16. The three owners overlap single-level top-k (1024 candidates)
with the packed gather using the shared GLM `auto` profile.
`TT_SPARSE_MLA_OVERLAP_PROFILE=off` serializes those operations. At a
chunk start of 128,000 cached tokens or later the owner instead ranks
2048 candidates in two levels and dispatches only selected rows. Only
compact dispatch enables L1 staging of frequently used history blocks.
Both routes supply the same 512 history winners to all six readers. A packed
forward selects the dispatch trace when either real chunk reaches the
threshold. Empty tail entries never select a route.

The cutoff counts tokens before the chunk. The ranking kernels still
apply causal limits in compressed keys. Short caches and unsupported
dispatch geometries retain gather. The per-stage maxima buffer is reused
by every owner. A mixed configuration captures two programs per real
chunk count and retains full gather workspace for short requests.

## Probe performance

Run `models/demos/deepseek_v3_d_p/tests/flash41/run_sc1.sh probes trace RESULT_DIR`
from the repository root for one local development pass. Replace `trace`
with `eager` for the eager leg. After ten warmup chunks, measure one
1,044,480-token prompt. Flash runs one stage, one active request and one
5,120-token chunk per forward (204 chunks), with two slots allocated. The GLM-5.3 `sc1_4x4_mtp_kv_share` reference has two
pipeline stages with two 2,560-token chunks in flight (408 chunks).
The different chunk boundaries give different probe labels.

The probes job uses the shared runner's single-stage service on the pytest
mesh. A separate prefill producer pushes through H2D and drains the shared
completion channel. The producer can queue work ahead of the active forward.
The shared CI summary computes rates over up to eight forward retirement
intervals on the producer clock. Time starts at the retirement on the
left of each window. TTFS starts before the first measured payload is
built and ends when the producer sees all 40 layer completions. Warmup,
compilation, capture and the final native record checks are outside timing.
The result directory retains `ranklogs/producer.log` and the mode JSON.

For an integration comparison on the same Galaxy and checkout, run
`models/demos/deepseek_v3_d_p/tests/flash41/run_sc1.sh direct trace DIRECT_DIR`
with the same inputs. This diagnostic submits prebuilt payloads in process
and times local callbacks. Compare the final record digests and the six
rates against the shared run. Only the shared path uses CI baselines.

The Flash gate requires complete retirement and finite positive throughput
at @5k, @50k, @100k, @255k, @510k and @1020k. Time from first submission
to first full chunk completion (TTFS) is a required diagnostic. Trace
replay retires all layers together and supplies no layer TTFT.

Calibrate on Rev C CI only. The CI wrapper reports all probes and fails
if the shared `perf_baselines.json` lacks a power-specific
`flash41/sc1_trace` or `flash41/sc1_eager` entry. Configure a two-sided
throughput target at each Flash probe using the GLM-5.3 per-probe margin
of 5%. Additional metrics are checked when configured. Short timing runs
check both available probes and TTFS without using long-prompt targets.
