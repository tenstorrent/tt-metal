# Galaxy 4x4 validation of the fused indexer stem (PR #67936): instructions for the agent running it

You are on a node with a 32-chip Blackhole Galaxy. Run the tests below on branch
`malimpic/indexer_fused_mla_layer_galaxy_4x4`, record the results in `indexer_fused_galaxy_4x4/`, and push them back
to the same branch. You test; you do not change the op or the layer.

**This is the second run.** The first run (`README.md` and `logs/` in this directory, tested at `d8818047b09`) passed
19 of 24 cases with both stems. The other 5, all Kimi K3.1, failed with both stems in the output gate's
`all_gather_minimal_matmul_async`: the test built the layer with its default Linear topology on both axes, and that op
refuses Linear on an axis the fabric wraps. Commit `9dc6d6ec9f6` makes the test pass the per-axis topology of the open
fabric (`per_axis_topology`), so every axis the fabric wraps now runs Ring, in the indexer stem and in every other
layer op. Re-run all 24 cases with both stems and write the results to `indexer_fused_galaxy_4x4/run2/`. Leave the
first run's files as they are.

This branch is PR #67936's branch (`malimpic/indexer_fused_mla_layer`: the sparse MLA layer with the fused indexer
stem, stacked on the op PR #67901) plus this file. Never push to either PR branch.

## Context

`ttnn.experimental.indexer_fused` replaces the sparse MLA indexer's stem (k / q projections, LayerNorm, RoPE, Hadamard,
index-cache write, head weights). It moves data only along the TP axis, as a Ring or a Linear chain depending on
whether the open fabric wraps that axis. `TtIndexerBase.score()` in `models/demos/deepseek_v3_d_p/tt/mla/indexer.py`
picks the stem:

- `DS_INDEXER_FUSED=1` runs `_fused_stem` (the op).
- Anything else runs `_chain_stem` (main's ops, unchanged).

Each indexer logs its choice once at INFO, e.g. `indexer stem: _fused_stem (layer slot 0, tp 4, key_only False,
DS_INDEXER_FUSED=1)`.

The earlier 8x4 run passed but skipped every 4x4 case. This run covers the whole sparse MLA layer on a 4x4 stage
under every 2D fabric the stage can open, with SP on either mesh axis, both models, chain and fused:
`test_sparse_mla_chunked_4x4_fabrics` in `models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py`
(2,560-token chunks, 640 rows per chip, each model's production fabric packet payload).

| Carve | Runner | Physical | Fabrics | Cases |
|---|---|---|---|---|
| Tray half (top or bottom 16 chips) | `run_4x4_stage_tests.sh --half top\|bottom` | [LINE, RING] | FABRIC_2D, TORUS_X | 8 (ids `-4x4-tray-`) |
| Sub-torus (2 columns of every row) | `run_subtorus_4x4_tests.sh` | [RING, RING] | FABRIC_2D, TORUS_X, TORUS_Y, TORUS_XY | 16 (ids `-4x4-subtorus-`) |

Case id: `<model>-4x4-<carve>-<fabric>-sp<sp_axis>`. Each fabric gives each axis Ring (wrapped) or Linear
(`per_axis_topology` in `models/demos/deepseek_v3_d_p/tt/tt_ccl.py`), and the test now hands that pair to the layer.
TP is the axis that is not SP:

| Fabric | sp0 (SP axis 0, TP axis 1): SP / TP | sp1 (SP axis 1, TP axis 0): SP / TP |
|---|---|---|
| FABRIC_2D | Linear / Linear | Linear / Linear |
| TORUS_X (wraps axis 1) | Linear / Ring | Ring / Linear |
| TORUS_Y (wraps axis 0) | Ring / Linear | Linear / Ring |
| TORUS_XY | Ring / Ring | Ring / Ring |

The 5 cases that failed in the first run are the ones with TP Ring. The FABRIC_2D cases are unchanged from the first
run; they are re-run so that the table comes from one SHA.

The two tray halves use disjoint chips and run in parallel. The sub-torus uses chips of both halves, so it runs alone,
after the tray runs have exited.

## Rules

- These runs go through the two 4x4 runner scripts (they narrow the Galaxy with `TT_VISIBLE_DEVICES` and a 4x4 mesh
  graph descriptor), not `scripts/run_safe_pytest.sh`: that script holds one lock for the whole box and resets the whole
  Galaxy, so two halves cannot run through it at once.
- Always set `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` (an op that waits longer raises instead of hanging) and wrap each
  run in `timeout`, as written below.
- Reset the box (`tt-smi -r`) only after a hang or a timeout, and only when no test process is running on it (check
  `pgrep -af pytest`). Never reset while the other half is still running. On a tt-sbatch Galaxy, where a reset inside
  the job container leaves the node undiscoverable (first run), do not reset: stop after the hang and record it.
- Do not modify the op, `indexer.py`, `test_sparse_mla.py` or the runner scripts to make a run pass. A failure is a
  result: record it and push it. If a case fails for a reason outside the layer (the fabric does not come up, the
  descriptor cannot be mapped), record the exact message.
- If console output stops for more than 10 minutes, suspect a hang.

## Setup

```bash
ls /dev/tenstorrent | grep -c '^[0-9]*$'        # must print 32
git fetch origin malimpic/indexer_fused_mla_layer_galaxy_4x4
git checkout malimpic/indexer_fused_mla_layer_galaxy_4x4   # or a fresh worktree on it
git submodule update --init --recursive
./build_metal.sh
[ -d python_env ] || ./create_venv.sh
source python_env/bin/activate
git rev-parse --short HEAD                      # record this: the SHA you tested (must contain 9dc6d6ec9f6)
git merge-base --is-ancestor 9dc6d6ec9f6 HEAD && echo HAS_TOPOLOGY_FIX
rm -rf /tmp/glm_5_3_mla_ref_cache /tmp/kimi_k3_1_mla_ref_cache
rm -rf galaxy_logs && mkdir -p galaxy_logs
# The tray halves' device map, generated once while the Galaxy is idle (both halves read it):
python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4
ls models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.$(hostname).yaml
```

Not a Blackhole Galaxy, or not 32 chips: stop and report that.

## Step 1: tray halves, in parallel (required)

The top half runs Kimi K3.1, the bottom half GLM-5.3, each first with the chain and then with the fused stem, so each
model's chain and fused runs use the same chips.

```bash
T=models/demos/deepseek_v3_d_p/tests
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60
tray() {  # tray <half> <model> <stem: chain|fused>
  local fused=0; [[ $3 == fused ]] && fused=1
  DS_INDEXER_FUSED=$fused timeout -k 1m 3600 $T/run_4x4_stage_tests.sh --half "$1" -- \
    $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics \
    -k "tray and $2" -vvv --tb=short -rs 2>&1 | tee "galaxy_logs/tray_$1_$2_$3.log"
  echo "tray $1 $2 $3 exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
}
( tray top kimi_k3_1 chain; tray top kimi_k3_1 fused ) &
( tray bottom glm_5_3 chain; tray bottom glm_5_3 fused ) &
wait
```

- Each log must show 4 cases: `{fabric_2d, torus_x} x {sp0, sp1}`. The summary line counts passed / failed / skipped.
- A skip on a tray case is a finding: record its reason (`-rs` prints it).

## Step 2: sub-torus (required, after step 1 has exited)

```bash
T=models/demos/deepseek_v3_d_p/tests
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60
pgrep -af pytest                                 # must print nothing
for stem in chain fused; do
  fused=0; [[ $stem == fused ]] && fused=1
  DS_INDEXER_FUSED=$fused $T/run_subtorus_4x4_tests.sh --timeout-s 7200 --expect 16 \
    $T/sparse_mla/test_sparse_mla.py::test_sparse_mla_chunked_4x4_fabrics -k 4x4_fabrics \
    2>&1 | tee "galaxy_logs/subtorus_${stem}.log"
  echo "subtorus $stem exit ${PIPESTATUS[0]}" | tee -a galaxy_logs/exit_codes.txt
done
```

- The script fails unless exactly 16 pass with no skip. A non-zero exit is a result, not something to work around:
  the log says which cases failed or skipped and why.
- If a hang or timeout leaves the box unusable for the fused run, reset it (`tt-smi -r`, nothing running) and run the
  fused round anyway.

## What to check and record

For every log:

- `grep "indexer stem:"`: in the fused logs every line with `key_only False` says `_fused_stem`; in the chain logs
  every line says `_chain_stem`.
- `grep -c "do not merge"` prints 0.
- Pass / fail / skip per case id, chain vs fused.
- Per case, the PCC lines (`grep -iE "pcc"`): fused close to chain.

Compare with the first run (`README.md` in this directory): each of its 5 failures should now pass, and every case
that passed there should still pass, with the same PCC on the FABRIC_2D cases.

Classify every failure:

- **Both stems fail the same case:** a gap in main's other layer ops (scorer, KV gather, sparse KV push, attention) on
  that fabric / SP axis, not in the fused op.
- **Only fused fails:** a fused-op bug. Record the case id, the error, and the triage report if a hang wrote one
  (`generated/tt-triage/triage.txt`).
- **Only chain fails:** record it; the fused op is not at fault.

## Report

Write `indexer_fused_galaxy_4x4/run2/README.md`:

- the SHA tested, the host, the date, and how the build was made if it differs from Setup;
- one table: rows = the 24 case ids, columns = chain result, fused result, and the PCC each reports;
- each failure with its class (above) and the first error line;
- per case, what changed against the first run;
- anything you had to do to the box (resets) and why.

Copy `galaxy_logs/` into `indexer_fused_galaxy_4x4/run2/logs/`. Then:

```bash
git add indexer_fused_galaxy_4x4
git commit -m "indexer_fused: Galaxy 4x4 layer results, run 2, per-axis topology (tested at <SHA>)"
git push origin malimpic/indexer_fused_mla_layer_galaxy_4x4
```
