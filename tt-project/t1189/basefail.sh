#!/bin/bash
# New tests of branch ttp/t1189-land run on their base commits (they must fail there).
set -u
R=/home/smarton/fasth3/tt-metal
W=/home/smarton/fasth3/data/t1189/tmp/basewt
H=$R/tt-project/harness/checks
T=models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py
O=/home/smarton/fasth3/data/t1189/tmp/basefail
run() {
  local base=$1; shift
  git -C "$W" checkout -q -f --detach "$base" || return 9
  git -C "$W" checkout -q 9974ce83830d -- "$T" || return 9
  echo "== base $base, test file of 9974ce83830d =="
  ( cd "$W" && FASTH3_TREE_COMPARISON="$W/ttnn/ttnn/comparison.py" PYTHONPATH="$H:$H/subproc" \
      /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest \
      -p fasth3_ltx_unit_fixtures "$@" > "$O.$base.out" 2>&1; echo "== pytest rc $? ==" )
  grep -E "^(FAILED|ERROR|PASSED)|^E  |passed|failed|error" "$O.$base.out" | cut -c1-260 | tail -24
}
git -C "$R" worktree add -q --detach "$W" 10709937cb22 || exit 9
run 10709937cb22 "$T::test_a_live_swap_keeps_the_host_time_state_in_step_with_the_device"
run b6a77fd244e6 "$T::test_a_pdd_students_small_reads_come_from_its_export" \
  "$T::test_a_turbo_adapters_time_embedder_edits_reach_the_host_state" \
  "$T::test_host_time_embedding_is_the_references" \
  "$T::test_timestep_inputs_fold_the_endpoint_embedding_in_at_the_gate"
git -C "$R" worktree remove --force "$W"
echo "== done =="
