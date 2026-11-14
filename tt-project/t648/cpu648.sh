#!/bin/bash
# t648 host-only tests by exact id on the t648 worktree's release build (no device: TT_VISIBLE_DEVICES stays as set).
set -o pipefail
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t648; cd $W || exit 3
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib PYTHONDONTWRITEBYTECODE=1
A=models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py; B=models/tt_dit/tests/models/minimax_h3/test_trace_release_minimax_h3.py
ids=()
for t in test_schedule_equality_is_bitwise test_row_plan_appends_then_restarts_then_refuses test_selector_routes_each_slot_to_its_role_row \
  test_capacity_env test_selected_rows_equal_the_on_device_tables test_tables_refuse_misuse test_pipeline_allocates_once_and_rewrites_per_new_schedule \
  test_pipeline_stays_on_device_when_tables_cannot_be_used test_pipeline_routes_a_slot_subset_onto_the_full_roles; do ids+=("$A::$t"); done
for t in test_cold_capture_keeps_the_audio_tpad_masks test_gate_off_releases_the_audio_traces_too test_untraced_denoise_releases_nothing \
  test_release_traces_still_drops_the_audio_tpad_masks; do ids+=("$B::$t"); done
# (r4, 2026-11-13 19:45 PST: head rebased onto ltx-rt 48aa8e0d444, which carries #647's fix; its three post-release audio tests run too.)
C=models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py::PreparationTest
for t in test_traced_decode_after_release_warms_eagerly_before_capture test_new_shape_with_a_live_trace_is_still_rejected \
  test_skipped_decode_warm_keeps_the_audio_warm_a_capture_needs; do ids+=("$C::$t"); done
echo "[t648] cpu tests at $(git rev-parse HEAD)"
python -m pytest -c pytest.ini --rootdir=. -p no:cacheprovider -q "${ids[@]}"
