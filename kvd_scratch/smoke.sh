#!/bin/bash
# usage: smoke.sh <log> <test ids...>: narrow kvd-pr dispatch tests on 8x4
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
log=$1; shift
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
args=(); for t in "$@"; do args+=("$T::$t"); done
env W=/home/pjosipovic/tt-metal-worktrees/kvd-pr LOGURU_LEVEL=WARNING timeout 2400 $S/kvd_run_mesh.sh ${MESH:-8x4} $log "${args[@]}" -x --tb=short > /dev/null 2>&1
grep -E "^PASSED|^FAILED|passed|failed|error:|SAFE_PYTEST_RESULT|TT_FATAL" $S/$log | grep -v "Unable to set" | sort -u | cut -c1-300 | tail -12
