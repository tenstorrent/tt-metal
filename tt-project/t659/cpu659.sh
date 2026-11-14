#!/bin/bash
# t659 host-only tests by exact id on the t659 worktree (no device). Same environment as harness/checks/ltx-unit-tests.sh.
set -o pipefail
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t659; H=/home/smarton/fasth3/tt-metal/tt-project/harness/checks; cd $W || exit 3
export FASTH3_TREE_COMPARISON="$W/ttnn/ttnn/comparison.py" PYTHONPATH="$H:$H/subproc:$W/models/tt_dit/tests/unit" PYTHONDONTWRITEBYTECODE=1
A=models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py; B=models/tt_dit/tests/models/minimax_h3/test_trace_release_minimax_h3.py
C=models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py
ids=()
for t in test_schedule_equality_is_bitwise test_row_plan_appends_then_restarts_then_refuses test_selector_routes_each_slot_to_its_role_row \
  test_capacity_env test_selected_rows_equal_the_on_device_tables test_tables_refuse_misuse test_pipeline_allocates_once_and_rewrites_per_new_schedule \
  test_pipeline_stays_on_device_when_tables_cannot_be_used test_pipeline_routes_a_slot_subset_onto_the_full_roles; do ids+=("$A::$t"); done
for t in test_cold_capture_keeps_the_audio_tpad_masks test_gate_off_releases_the_audio_traces_too test_untraced_denoise_releases_nothing \
  test_release_traces_still_drops_the_audio_tpad_masks; do ids+=("$B::$t"); done
for t in test_pipeline_retains_all_warmed_shapes_until_capture test_skipped_decode_warm_keeps_the_audio_warm_a_capture_needs \
  test_untraced_nonpersistent_policy_still_releases_buffers test_recorded_buffers_are_instance_and_shape_bound \
  test_removed_replaced_or_foreign_manager_rejected_before_capture test_unwarmed_collective_rejected_without_sync_and_scope_restored \
  test_failed_or_interrupted_warm_does_not_prepare test_eager_after_capture_requires_release test_buffer_scope_rejects_nesting_and_preserves_indices \
  test_release_invalidates_preparation test_traced_decode_after_release_warms_eagerly_before_capture test_new_shape_with_a_live_trace_is_still_rejected \
  test_eager_warm_compiles_the_replay_input_copy test_stale_record_from_a_transient_untraced_decode_warms_and_captures \
  test_stale_record_with_its_own_trace_live_releases_and_recaptures test_valid_record_goes_straight_to_capture; do ids+=("$C::PreparationTest::$t"); done
for t in test_ltx_vocoder_decodes_without_scope_or_preparation test_audio_gathers_persistent_only_inside_h3_scope; do ids+=("$C::LtxUnchangedTest::$t"); done
echo "[t659] cpu tests at $(git rev-parse HEAD): ${#ids[@]} ids"
/home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures \
  --rootdir=. --confcutdir=. -o junit_xml= "${ids[@]}" 2>&1 | grep -vE "DEBUG|Config\{"; rc=${PIPESTATUS[0]}
rm -rf $W/generated; exit $rc
