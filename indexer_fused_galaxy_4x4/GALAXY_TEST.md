# Galaxy 4x4 validation of the fused indexer (PRs #67901 / #67936): instructions for the agent running it, run 3

You are on a node with a 32-chip Blackhole Galaxy. Run the tests below on branch
`malimpic/indexer_fused_mla_layer_galaxy_4x4`, record the results in `indexer_fused_galaxy_4x4/run3/`, and push them
back to the same branch. You test; you do not change the op, the layer or the tests.

This branch is PR #67936's branch (`malimpic/indexer_fused_mla_layer`: the sparse MLA layer with the fused indexer
stem, stacked on the op PR #67901, branch `malimpic/indexer_fused_experimental`) plus this directory. Never push to
either PR branch.

## Context

`ttnn.experimental.indexer_fused` replaces the sparse MLA indexer's stem. It moves data only along the TP axis, as a
Ring or a Linear chain.

- Run 1 (`README.md`, `logs/`) and run 2 (`run2/`) ran the whole sparse MLA layer on the 4x4 carves. Run 2 passed all
  24 cases with both stems.
- Since run 2, the op refuses `topology=Ring` (TP group of 3 or more) unless the open fabric wraps the TP axis with
  its closing link wired: a ValueError, `topology=Ring needs a fabric that wraps the TP axis`. The layer passes the
  fabric's per-axis topology, so it never asks for such a Ring.
- The op now has its own 4x4 test,
  `tests/ttnn/unit_tests/operations/experimental/indexer_fused/galaxy/test_indexer_fused_galaxy_4x4_bh.py`, run
  through `galaxy/run_galaxy_4x4.sh` in the same directory. Per layout it opens every fabric the layout allows and runs
  both models (Kimi K3.1, GLM-5.3) at the stage chunk (640 rows per SP chip), SP on either axis:
  - `test_galaxy_4x4`: Linear along TP, and Ring where the fabric wraps TP. Accuracy over a three-chunk schedule on
    all 16 chips, then the device time of 10 back-to-back traced replays, logged as an `INDEXER-FUSED-PERF` line.
  - `test_galaxy_4x4_ring_refused`: Ring along a TP axis the fabric does not wrap must be refused.

| Layout | `--layouts` | Physical | Fabrics | `test_galaxy_4x4` | `test_galaxy_4x4_ring_refused` |
|---|---|---|---|---|---|
| Tray half | `tray` (with `--half top` or `bottom`) | [LINE, RING] | FABRIC_2D, TORUS_X | 10 | 3 |
| Sub-torus | `subtorus` | [RING, RING] | TORUS_X, TORUS_Y, TORUS_XY | 20 | 2 |

Case id: `<layout>-<fabric>-<model>-sp<sp_axis>-<linear|ring>`. The production 4x4 prefill stage is
`tray-FABRIC_2D_TORUS_X-<model>-sp1-linear` (SP on the axis-1 ring, TP on the axis-0 line).

This run has two goals: the op test's results and device times on real 4x4 carves (they become the 4x4 perf gate),
and a fused-stem re-run of the layer's 24 4x4 cases to confirm the refusal changed nothing there.

## Rules

- Use the runner scripts below, not `scripts/run_safe_pytest.sh`: that script holds one lock for the whole box and
  resets the whole Galaxy, so two halves cannot run through it at once.
- Always set `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` and wrap each run in `timeout`, as written below.
- On a tt-sbatch Galaxy (a reset inside the job container leaves the node undiscoverable, found in run 1), never run
  `tt-smi -r`: after a hang, stop and record it. Elsewhere, reset only after a hang and only when no test process is
  running (`pgrep -af pytest` prints nothing).
- Do not modify the op, the layer, the tests or the runner scripts to make a run pass. A failure is a result: record
  it and push it.
- If console output stops for more than 10 minutes, suspect a hang.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_mla_layer_galaxy_4x4
git checkout malimpic/indexer_fused_mla_layer_galaxy_4x4   # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh                                 # with the profiler: no --disable-profiler (the device times need it)
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                       # record this: the SHA you tested
git merge-base --is-ancestor 31fd00b510a HEAD && echo HAS_RUN3_CHANGES
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
rm -rf galaxy_logs && mkdir -p galaxy_logs
python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4   # tray-half device map, Galaxy idle
```

If the disk cannot hold a build with the profiler, build with `--disable-profiler`, say so in the report, and run
anyway: `test_galaxy_4x4` then checks accuracy and fails at `Real-time profiler must be active` before timing. Record
those cases as "accuracy passed, not timed".

## Step 1: op test on both tray halves, in parallel

```bash
OP=tests/ttnn/unit_tests/operations/experimental/indexer_fused/galaxy/run_galaxy_4x4.sh
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60
op() {  # op <half> <layout>
  timeout -k 1m 1800 $OP --half "$1" --layouts "$2" -- -v --timeout=600 -rs 2>&1 | tee "galaxy_logs/op_$2_$1.log"
  echo "op $2 $1 exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
op top tray &
op bottom tray &
wait
```

Each log must end with 13 passed (10 `test_galaxy_4x4`, 3 `test_galaxy_4x4_ring_refused`).

## Step 2: op test on the sub-torus (after step 1 has exited)

```bash
pgrep -af pytest                                 # must print nothing
op top subtorus                                  # --half does not apply to the sub-torus
```

The log must end with 22 passed (20 + 2).

## Step 3: the layer's 4x4 cases with the fused stem

The same cases as run 2, fused stem only.

```bash
T=models/demos/deepseek_v3_d_p/tests
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60
tray() {  # tray <half> <model>
  DS_INDEXER_FUSED=1 timeout -k 1m 3600 $T/run_4x4_stage_tests.sh --half "$1" -- \
    $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics \
    -k "tray and $2" -vvv --tb=short -rs 2>&1 | tee "galaxy_logs/layer_tray_$1_$2_fused.log"
  echo "layer tray $1 $2 fused exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
tray top kimi_k3_1 &
tray bottom glm_5_3 &
wait
pgrep -af pytest                                 # must print nothing
DS_INDEXER_FUSED=1 $T/run_subtorus_4x4_tests.sh --timeout-s 7200 --expect 16 \
  $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics -k 4x4_fabrics \
  2>&1 | tee galaxy_logs/layer_subtorus_fused.log
echo "layer subtorus fused exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
```

Each tray log: 4 passed. Sub-torus: 16 passed (the script fails on any skip).

## What to check and record

- Op test: per case id, pass / fail, and the median / min / max from its `INDEXER-FUSED-PERF` line
  (`grep INDEXER-FUSED-PERF`). Note the production stage case of each model. For reference, the same op on the QuietBox
  2's 1x4 ring of 4: Kimi K3.1 29.3 us Ring, 32-33 us Linear; GLM-5.3 51 us either way.
- Op refusals: every `test_galaxy_4x4_ring_refused` case passes (the ValueError was raised).
- Layer: every `indexer stem:` line says `_fused_stem`; `grep -c "do not merge"` prints 0; per case, the index-cache
  and output PCC, compared with run 2's fused column (`run2/README.md`).
- A failure: the case id, the first error line, and the triage report if a hang wrote one
  (`generated/tt-triage/triage.txt`).

## Report

Write `indexer_fused_galaxy_4x4/run3/README.md`:

- the SHA tested, the host, the date, and how the build was made;
- table 1, the op test: one row per case id (tray top, tray bottom, sub-torus), result, median / min / max us;
- table 2, the op refusals;
- table 3, the layer: the 24 case ids, fused result and PCC, and the change against run 2;
- every failure with its first error line, and anything you did to the box.

Copy `galaxy_logs/` into `indexer_fused_galaxy_4x4/run3/logs/`. Then:

```bash
git add indexer_fused_galaxy_4x4
git commit -m "indexer_fused: Galaxy 4x4 run 3, op 4x4 test and layer fused re-run (tested at <SHA>)"
git push origin malimpic/indexer_fused_mla_layer_galaxy_4x4
```
