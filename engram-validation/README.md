# Galaxy Engram prefill validation

Review target `f39b2f705ce49c1e5ffd044545c0e43c55debf57`. This branch holds evidence separately from the code. The comparison starts at `f38ddc38ddbd842c8bb085a542790089f48c2c5d`, which includes the original optional device implementation and build compatibility fixes.

## Results

* The new Galaxy regression passed on an 8 × 4 Blackhole mesh in 20.23 seconds of pytest time, 28 seconds with the wrapper. The hash and layout suite passed all three CPU tests. CI adds one section limited to three minutes in an existing 32-minute job. The budget verifier reports 2,469 minutes before and after across the suite. Actual hosted runtime remains unknown. The repository import check flagged two unchanged test files. Other applicable hooks passed.
* [Checkpoint checks](real.json) cover fresh, resumed, partially padded and repeated input, then a return to the original prompt. All 14 checks passed. All 10 output digests equal the balanced case in the [prior gate](https://github.com/tenstorrent/tt-metal/blob/e801dcfb033db747dc5d07142d605392f3b5c204/models/demos/deepseek_v41_flash_d_p/tests/engram51/results/link_gate.json). The two projections use the full weight on every chip. These tests exercise 5,120 tokens split evenly over 32 chips, outside the model.
* [Native profile](native.json) reports the slowest chip per invocation over 12 pairs after three warm-ups. Both this and the checkpoint check initialize the referenced pages of full-size tables. Each replay uses 89 workers per chip. Median replay was 163.86 µs versus 227.73 µs eager. Useful DRAM and peak reply link estimates are 18.48 and 50.60352 µs divided by measured time, about 11.28% and 30.88% during replay. These are traffic estimates. See [routing assumptions](https://github.com/tenstorrent/tt-metal/blob/e801dcfb033db747dc5d07142d605392f3b5c204/models/demos/deepseek_v41_flash_d_p/tests/engram51/LINKS.md).
* [Full-table wall time](full.json) gives all 30 samples per case in microseconds per call. This run enables trace allocation tracking. Each stage exercises original, repeated and restored inputs. Single calls include synchronization. The batch of 16 amortizes one wait over 16 calls.

## Reproduction

Use a clean worktree of the review target with initialized submodules and an allocated Galaxy. Fetch the research revision below and save the accompanying constructor.patch outside the checkout as $PATCH. Build with `./create_venv.sh`, `source python_env/bin/activate` and `./build_metal.sh --disable-warnings-as-errors`. Verify that ttnn and the native libraries resolve to this checkout. Set W to the trusted Flash 1017 checkpoint with its inference package, TOKENS to the agentic_cc JSON with token_ids and C to a private scratch directory with 220 GB free. Export all three. Do not publish checkpoint data.

```bash
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
F=models/demos/deepseek_v41_flash_d_p
T=$F/tests/engram51
MOCK=$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m pytest "$F/tests/test_engram_hash.py" -vv --durations=0
scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$F/tests/test_engram_galaxy.py::test_engram_galaxy[blackhole-device_params0-mesh_device0]" -vv -s --durations=0

git archive e801dcfb033db747dc5d07142d605392f3b5c204 "$T" | tar -x
git apply "$PATCH"
for script in cache oracle pages; do
  TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/$script.py" || exit 1
done
export ENGRAM51_RUN=1 ENGRAM51_METHOD=direct_balanced
item="$T/test_galaxy.py::test_galaxy[blackhole-device_params0-mesh_device0]"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m pytest --collect-only -q "$item"
run_review_check() {
    git rev-parse HEAD
    scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$item" -vv -s --durations=0
    local rc=$?
    echo "wrapper_rc=$rc"
    return "$rc"
}
ENGRAM51_PAGES=1 run_review_check >real.log 2>&1 || exit 1
ENGRAM51_PAGES=1 ENGRAM51_TRACE=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/rawnative" run_review_check >native.log 2>&1 || exit 1
ENGRAM51_TRACE=1 TT_METAL_TRACE_ALLOC_TRACKING=1 run_review_check >full.log 2>&1 || exit 1
python "$T/evidence.py" real.log --out real.json
python "$T/timeline.py" rawnative/.logs/profile_log_device.csv --methods direct_balanced --replay --out native.json
python "$T/trace_report.py" full.log >full.json
```

Require a passing item, wrapper PASS and zero return code for each device run. The research harness was staged locally under tests/engram_review for the recorded runs. Its constructor adaptation is the only code change from the research harness. Keep it out of the review branch.
