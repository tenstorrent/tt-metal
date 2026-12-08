#!/usr/bin/env bash
# Task 1456, first wait stage (on_pass_cmd: the daemon runs it model-free once line 2 of
# `ttp task FastH3 show 1463` reads `status: done`): fast-forward local branch ttp/t1456-flash-land to
# the final head task 1463 names (the tip of t1463-land). No other edit, no device job, no push.
# Exit 0 writes nothing to $TTP_RESULT, so the daemon moves on to the next wait (the Flash file on ltx-rt).
# Exit 3: the head cannot be told or fast-forwarded; a model run decides.
set -uo pipefail
ROOT=${T1456_ROOT:-/home/smarton/fasth3/tt-metal}
TTP=${T1456_TTP:-$ROOT/tt-project/harness/bin/ttp}
LAND=ttp/t1456-flash-land
SRC=t1463-land
FLASH=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py
cd "$ROOT" || exit 3
stop() { echo "ff1456: $*"; exit 3; }
say() { echo "ff1456: $*"; "$TTP" note "$*" >/dev/null 2>&1 || true; }

old=$(git rev-parse -q --verify "refs/heads/$LAND") || stop "no local branch $LAND"
if git cat-file -e "origin/ltx-rt:$FLASH" 2>/dev/null; then
    say "task #1456: the Flash pipeline file is already on ltx-rt; local branch $LAND stays at ${old:0:12}, no fast-forward"
    exit 0
fi
tip=$(git rev-parse -q --verify "refs/heads/$SRC") || stop "no local branch $SRC to fast-forward to"
if [ "$tip" = "$old" ]; then
    echo "ff1456: $LAND is already at ${tip:0:12}"
    exit 0
fi
"$TTP" task FastH3 show 1463 2>/dev/null | grep -qF "${tip:0:10}" ||
    stop "task 1463's record does not name the tip of $SRC (${tip:0:12}) as its head"
git merge-base --is-ancestor "$old" "$tip" || stop "${tip:0:12} does not descend from $LAND (${old:0:12})"

# A branch checked out in a worktree moves there; one checked out nowhere moves by its ref.
wt=$(git worktree list --porcelain | awk -v b="branch refs/heads/$LAND" '/^worktree /{w=substr($0,10)} $0==b{print w; exit}')
if [ -n "$wt" ]; then
    [ -z "$(git -C "$wt" status --porcelain --untracked-files=no)" ] || stop "worktree $wt has uncommitted changes"
    git -C "$wt" merge --ff-only "$tip" >/dev/null || stop "merge --ff-only $tip failed in $wt"
else
    git update-ref "refs/heads/$LAND" "$tip" "$old" || stop "update-ref of $LAND failed"
fi
say "task #1456: local branch $LAND fast-forwarded from ${old:0:12} to ${tip:0:12}, the final head of task #1463 (local commits, not on the remote); nothing pushed from here: re-review task #1457 reviews and pushes that head"
exit 0
