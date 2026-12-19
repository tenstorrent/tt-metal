# Flash 1017 prefill | 51kj

[Latest routing experiments, full-table latency and utilization](LINKS.md)

[Fast split lookup and measured utilization](ISSUE.md)

Base revision `0f3f1830a2e` contains P.87. Compare its optional on-device lookup with other implementations using the same table placement, input format and two downstream projections. A chip receives 640 input IDs shared by the four columns of a mesh row. After lookup each chip owns a disjoint 160-token output and applies the complete 6,144 × 25,600 weight at each of layers 1 and 14. This measures an operator slice. The intervening decoder layers, attention and KV history transfer are outside its boundary.

## Reproduce on a single Blackhole Galaxy

Use an isolated checkout with submodules, run `./create_venv.sh`, activate `source python_env/bin/activate` and run `./build_metal.sh --disable-warnings-as-errors`. This revision uses deprecated forwarding headers. Point W at the trusted Flash 1017 checkpoint with its inference package, TOKENS at the agentic_cc input JSON containing token_ids, C at a new private directory on local disk with 220 GB free. Keep checkpoint data and derived tensors local.

```bash
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
export ENGRAM51_RUN=1
T=models/demos/deepseek_v41_flash_d_p/tests/engram51
MOCK=$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/cache.py"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/oracle.py"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m pytest "$T/test_offline.py" -vv -s
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m pytest --collect-only -q "$T/test_galaxy.py"
scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$T/test_galaxy.py::test_galaxy" -vv -s --durations=0
```

Repeat clean in a fresh process and compare every SHA-256 in ENGRAM51 records. Separately add `--profile` before the test path for device data. Set `ENGRAM51_PROBE=1` for a diagnostic run. The probe adds local completion notifications and reads the hardware cycle clock on the hub. Its five consecutive intervals cover ID exchange, waiting for hash work and natural IDs, waiting for returns, pointer processing, and conversion. These include waits and overlap. The slowest chip can change between intervals. Never sum maxima across chips or use instrumented times for the clean comparison.

The checkpoint implementation supplies hash indices. CPU rows come from raw FP8 weights and scales, rounded in groups of 16 using an independent floating-point BFP8 reference. Require exact rows, pad zeros, embedding IDs, history and consumed explicit tail, repeated input and A/B/A identity. Check both full projections on the first input against FP32 multiplication of rounded inputs with BF16 output (PCC ≥ 0.999 and relative L2 ≤ 0.02). Check bitwise repeated projections. Measure 20 synchronized wall times per stage after three warm-ups. Combined timing includes both projections with one shared lookup, excludes initial uploads, fixture generation, compilation and verification.

## Controls and evidence

Select `ENGRAM51_METHOD=baseline,direct` to run both implementations with identical resident tables and input fixtures after a single upload. Distributed direct is opt-in and requires 32 chips, 5,120 tokens and both 24-slot tables. Override the repetition count with `ENGRAM51_REPS` only for diagnostic runs.

For each run create a new log. The first line should be `git rev-parse HEAD` and the final line `wrapper_rc=<exit status>`. Keep the full pytest output between them. Use `python "$T/evidence.py" --out /tmp/engram-results.json <log> ...` to reject missing cases, pytest failures masked by Tracy, bad projection scores and disagreeing output digests. Never commit raw checkpoint data, token sequences or profiler traces.

The original result at ad236c5f921 predates the double-precision comparator. Its single-precision reductions produced impossible correlations. Retain its timing samples and bitwise digests only. Accept its projection outputs only when a rerun with the corrected comparator has identical digests.

## Diagnostic loading and profiler isolation

For fast iterations on these four cases only, first run `TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/pages.py"` outside the lock, after the two original fixture steps. `ENGRAM51_PAGES=1` then allocates the same full-size device tables but initializes only the union of addressed 64-row pages at their original owner and address. Regenerate after any change of cases, checkpoint or sharding. Leave this unset for final clean comparisons.

With `--profile` or device profiling enabled, `ENGRAM51_TIMELINE=1` runs 12 synchronized lookups then 12 projections per layer without device-to-host tensor reads. Use for profiler attribution only. No correctness claim can be made from this mode. The independent tests with the flag unset must pass.

## Device timing, model and uncertainty

The successful device profiler command used revision 76145bfb4a7. Use a fresh directory for each raw run. The first attempt with Tracy crashed in synchronization even without tensor readback. This recipe uses TT-Metal's hardware profiler directly.

```bash
export P="$PWD/generated/engram-native"
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$P" ENGRAM51_PAGES=1 ENGRAM51_TIMELINE=1 ENGRAM51_METHOD=baseline,direct scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$T/test_galaxy.py::test_galaxy[blackhole-device_params0-mesh_device0]" -vv -s --durations=0
python "$T/timeline.py" "$P/.logs/profile_log_device.csv" --out "$T/results/raw1.json"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/traffic.py" > "$T/results/traffic.json"
python "$T/model.py" > "$T/results/model.json"
```

The CSV supplies the 1,350 MHz clock. On each chip use the interval from first kernel start to final kernel end, take the slowest of 32 per repetition, discard the first two calls, then take the median of ten. No cross-chip absolute timestamps. Allocation reserves room for up to 66 workers on baseline. The profiler actually sees 65. The projection uses 100 of 120 workers. Hardware constants come from RA.1_roofline.py at 554541d6bae in the demo's galaxy_8x4-full ledger and tech_reports/CCLs/CCL_bandwidth.md. Utilization is useful payload divided by peak capacity during measured device time. No bus counters. The model assumes one projection weight read, minimum row traffic, two active links per direction and the programmed routing plane across hops. It excludes headers, contention, retransmissions, intermediate spills and cache effects. The stage model calibrates this specific shape against an independent instrumented run. Do not extrapolate its fitted times beyond this shape.

## Selecting the implementation

`EngramLookup(..., direct=False, parallel=False)` preserves the original defaults. These switches are operator-level experiments and do not change the full model runner.

| ENGRAM51_METHOD | direct | parallel | What runs |
| --- | --- | --- | --- |
| baseline | False | False | Owner hashes, sender scans all lists, hub reconstructs pointers, 24 converters |
| range | False | True | Owner hashes, sender visits only its lists, 48 converters reconstruct their own pointers |
| direct | True | False | Requester hashes and plans, explicit grouped requests and ordered replies, 24 converters |
| direct48 | True | True | Same request protocol with 48 converters |

A logical table is one hash function's contiguous interval of rows. A physical shard is the consecutive range assigned to a device. A physical shard intersects at most two logical tables per layer. A logical table intersects at most three physical shards. The specialized paths check these assumptions and require 8 × 4, 5,120 tokens and two layers. The new range path assigns each converter a single layer and logical table. That worker reads metadata only from the two or three possible owners, checks the count, and packs five 32-token groups. Every source can return at most 2 × 2 × 160 rows to one chip. At four bytes per row plus a count, that metadata fits one 4,160-byte packet. The sender fast path uses the one-to-one mapping from the 32 hash cores to the 32 destination chips. Neither optimization changes the representation of the 272-byte table rows.

Use the earlier native command with `ENGRAM51_METHOD=range,direct48` and a different profiler directory, then run timeline.py with `--methods range,direct48`. For a complete clean comparison, unset ENGRAM51_TIMELINE, ENGRAM51_PAGES, ENGRAM51_PROBE, TT_METAL_DEVICE_PROFILER, and set `ENGRAM51_METHOD=baseline,direct48,range,direct`.
