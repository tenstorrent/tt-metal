# Handoff: rotating Flag multicast fix, Blackhole Galaxy validation

## Goal

Run two DiDT tests on a Blackhole Galaxy (GLX), first on the baseline commit and then on the branch, and report
the difference: hangs, determinism failures, and timing.

The branch changes the multicast helper library (`ttnn/cpp/ttnn/kernel_lib/mcast`). Rotating Flag multicast senders
now send VALID from a separate, immutable sender-local semaphore instead of the data-ready semaphore they clear and
receive on. The fix targets a hang where a late NoC read of the cleared cell delivered INVALID. The duty-cycle test
below is the reproducer for that hang, so the baseline may hang and the branch should not.

## Revisions

| Role | Ref | Commit |
|---|---|---|
| Baseline | main, the branch's merge base | `689bc719ca6` |
| Candidate | `sjovic/mcast` on `origin` | branch tip; code changes are `e7201cde2b2` and `101df94ba70`, and the next commit only adds this file |

Confirm the baseline with `git merge-base origin/main origin/sjovic/mcast`, and record the candidate tip with
`git rev-parse origin/sjovic/mcast`.

## Setup (once)

```bash
git clone https://github.com/tenstorrent/tt-metal.git && cd tt-metal   # or reuse an existing checkout
git fetch origin sjovic/mcast
```

For each revision:

```bash
git checkout <commit>
git submodule update --init --recursive
./build_metal.sh                     # host code differs between the revisions; always rebuild after checkout
./create_venv.sh --force             # if python_env is missing or was built for the other revision
source python_env/bin/activate
export TT_METAL_CACHE=$PWD/built_<baseline|candidate>   # separate kernel cache per revision
```

Use a separate `TT_METAL_CACHE` per revision, or clear the cache between them. On this machine both revisions shared
one cache directory key, and it is not verified that kernel cache hashes cover header changes.

Make sure `TT_METAL_HOME`, `TT_METAL_RUNTIME_ROOT` and `PYTHONPATH` are unset or point at the checkout being tested.

## Tests

Run both tests on the baseline first, then both on the candidate. Run from the repository root. Do not run tests
in parallel.

### 1. FF1 matmul DiDT

```bash
pytest "tests/didt/test_ff1_matmul.py::test_ff1_matmul[blackhole-galaxy-without_gelu]" \
  --didt-workload-iterations=50000 --determinism-check-interval=50 --timeout=0
```

### 2. Duty cycle (hang reproducer)

```bash
TT_MESH_GRAPH_DESC_PATH=tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto \
TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
pytest "tests/didt/test_duty_cycle.py::test_duty_cycle[blackhole-duty-5-rep-1000x-all]" \
  --didt-workload-iterations=10 --determinism-check-interval=1 --timeout 3600 -s -v --tb=short
```

`TT_METAL_OPERATION_TIMEOUT_SECONDS=30` turns a device hang into an operation timeout instead of an indefinite wait.

## If a test hangs or times out

1. Before resetting, capture the stall state with `python3 tools/tt-triage.py --disable-progress` and save its
   output with the test log.
2. Reset with `tt-smi -r`, then confirm the devices come back before the next run.
3. Record which revision, which test, and the iteration or elapsed time at which it stopped.

## What to report

For each test and revision:

| Field | Notes |
|---|---|
| Result | pass, fail, hang/timeout, or determinism mismatch |
| Wall time | total test time |
| Iterations completed | for a hang, where it stopped |
| Determinism | any mismatch, with the iteration number |
| Timing | any per-iteration or per-op timing the test prints; compare candidate against baseline |
| Logs | full pytest output, plus triage output for any hang |

Then summarize the difference: whether the baseline reproduced the hang, whether the candidate is free of hangs and
determinism failures, and any timing change. On a single Blackhole board the candidate was about 30–40 ns slower per
2D matmul op (0.1–0.3%); a difference of that size is expected and was accepted.

## Optional, if time allows

The fix plan asks for 30 candidate trials of the duty-cycle test with zero hangs. If the single runs above go
cleanly, repeat test 2 on the candidate up to 30 times and report the count of passes and hangs.

## Out of scope

Do not modify code, rebase, or push. Report results only.
