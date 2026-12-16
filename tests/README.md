# TT-Metal tests

This README used to document the ttnn op sweep framework (`tests/sweep_framework/`) and the ttnn unit test runner
(`tests/ttnn/unit_test_runner.py`). Both were removed with ttnn; there is no replacement runner.

What is here now:

- `tests/tt_metal/`: the C++ gtest suites (built with `./build_metal.sh --build-tests`, binaries under
  `build/test/tt_metal/`). Run them directly with `--gtest_filter`, or through the scripts below.
- `tests/scripts/`: suite runners, e.g. `run_cpp_unit_tests.sh`, `run_cpp_fabric_tests.sh`, `run_tools_tests.sh`,
  and the multi-host / fabric CPU-only drivers under `tests/scripts/multihost/`.
- `tests/pipeline_reorg/`: the CI job definitions that call those runners.
- `tools/tests/`: Python tests of the tools (tt-run in `tools/tests/tt_run/`, tt-triage in `tools/tests/triage/`), run
  with `python3 -m pytest tools/tests/...`.
