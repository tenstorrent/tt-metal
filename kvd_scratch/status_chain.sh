#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
true

KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 st_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -k "replay and not no_replay and not mixed or replay_mixed" -v --tb=short
echo "parts: $(grep -c '^PASSED tests' $S/st_parts.log) passed, $(grep -c '^FAILED tests' $S/st_parts.log) failed, $(grep -c '^SKIPPED' $S/st_parts.log) skipped $(tail -1 $S/st_parts.log)"
grep -m3 "Downgrading\|SKIPPED \[" $S/st_parts.log | cut -c1-200
grep "^FAILED tests" $S/st_parts.log | cut -c1-200 | head
