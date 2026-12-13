#!/usr/bin/env bash
# Task 1788: put the code commit on a land branch at the ltx-rt tip and test it there.
# Run in the task's worktree once tasks 1781 and 1783 are past their device jobs. Starts no push.
# Exit 0: the land branch is ready (then: ttp push --detach from it). Exit 2: needs a person's read.
set -u
main() {
    W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1788
    CODE=${1:-608e213b7de3e238bca3125ff11bd90f876da76b}
    LAND=ttp/t1788-audio-decode-traces-release-a-length-s-k-land
    PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
    cd "$W" || return 2
    [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "land: the worktree has uncommitted changes"; return 2; }
    git fetch -q origin ltx-rt || { echo "land: fetch failed"; return 2; }
    git switch -q -C "$LAND" origin/ltx-rt || return 2
    if ! git cherry-pick "$CODE" >/dev/null 2>&1; then
        echo "land: cherry-pick of $CODE onto $(git rev-parse --short=12 origin/ltx-rt) conflicts:"
        git status --short | grep -E '^(U|.U|AA|DD)' || true
        echo "land: keep task 1783's lines in the pipeline module; ours is one comment line"
        return 2
    fi
    PYTHONPATH=$W:/home/smarton/fasth3/tt-metal/ttnn:/home/smarton/fasth3/tt-metal/tools timeout 300 "$PY" -m pytest \
        --rootdir=. --confcutdir=. --noconftest -q -p no:cacheprovider \
        models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py \
        models/tt_dit/tests/unit/test_ltx_audio_trace_control.py \
        models/tt_dit/tests/unit/test_trace_capture_hold.py 2>&1 | tail -3
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "land: tests fail on the land branch"; return 2; }
    git diff --numstat origin/ltx-rt...HEAD
    echo "land: ready $(git rev-parse HEAD) on $(git rev-parse --short=12 origin/ltx-rt); next: ttp push --detach"
}
main "$@"
