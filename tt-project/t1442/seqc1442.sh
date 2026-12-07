#!/bin/bash
# seqc1442.sh: the device jobs left for task #1442 after the build worktree t1140-land was swept (13:23 PST 12-07),
# one job of ours in blx04's line at a time (coordinator's update of 12:10 PST), on this task's own build:
#   1. waits for build1442.sh to end clean (tt-project/t1442/build1442.done = 0);
#   2. keeps the kernel cache warm: the cache in /home/smarton/fasth3/data/t1442/jit was built under the old build
#      path, so the old path becomes a link to this task's build of the same commit (run1442.sh then passes the old
#      path as TT_METAL_RUNTIME_ROOT). A path that is a checkout again, or holds files, is left alone;
#   3. chain cC3: arm L3 (label L at 3 forwards; update of 13:00 PST), seeds 44, 42, 43;
#      chain cC1: Ls+Lf, chain cC2: La+Lv (the one-switch arms of the 12:45 PST order, seeds 44 and 42);
#      chain cH2: one more short arm H job (update of 13:00 PST: only after the one-switch arms), seeds 44, 42, 43.
# Exit: 99 at once on a device fault; else the first failing chain's code; 21/22 when the build is missing or failed.
#   ttp detach seqc1442 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1442/seqc1442.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1442; TTP=$P/harness/bin/ttp
OLD=$P/worktrees/t1140-land; NEW=$P/worktrees/t1442-build
say() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') seqc1442: $*"; }
i=0
while [ ! -e $D/build1442.done ]; do
    i=$((i + 1)); [ $i -le 240 ] || { say "no build1442.done after 2 h"; exit 21; }
    sleep 30
done
[ "$(cat $D/build1442.done)" = 0 ] || { say "the build ended $(cat $D/build1442.done): nothing submitted"; exit 22; }
if [ -L $OLD ]; then
    [ "$(readlink -f $OLD)" = "$NEW" ] && say "link $OLD -> t1442-build is there" || say "$OLD links elsewhere: left alone, kernels compile cold"
elif [ -e $OLD/.git ] || [ -n "$(find $OLD -type f -print -quit 2>/dev/null)" ]; then
    say "$OLD holds files again: left alone, kernels compile cold"
else
    [ ! -d $OLD ] || find $OLD -depth -type d -empty -delete
    if [ -e $OLD ]; then
        say "$OLD could not be emptied: left alone, kernels compile cold"
    elif ln -s t1442-build $OLD; then
        say "linked $OLD -> t1442-build"
        $TTP machines change add blx04 "symlink tt-project/worktrees/t1140-land -> t1442-build (same commit 74d30a3909cd) so the kernel cache built under the swept build path stays warm for task 1442's jobs" \
            --undo "rm $OLD" --expires 3d || say "the ledger entry for the link failed: add it by hand"
    fi
fi
F4=ex4fl-10-f4-eu-s44-w,ex4fl-10-f4-eu-s44,ex4fl-10-f4-eu-s42
F3=ex4fl-10-f3-eu-s44-w,ex4fl-10-f3-eu-s44,ex4fl-10-f3-eu-s42,ex4fl-10-f3-eu-s43
F8=ex4fl-10-f8-eu-s44-w,ex4fl-10-f8-eu-s44,ex4fl-10-f8-eu-s42,ex4fl-10-f8-eu-s43
first=0
run() {  # <name> <label(s)> <plan> <max jobs> <runner>
    local rc=0
    # a restart of this sequencer keeps its place: a chain whose last job ended clean is not run again
    if [ "$(tail -1 $D/$1.state 2>/dev/null | cut -f2,4,5 | tr '\t' ' ')" = "end completed 0" ] && [ "$(cat $D/$1.done 2>/dev/null)" = 0 ]; then
        say "chain $1 ($2) ended clean before this start: skipped"; return 0
    fi
    RUN1442=$5 bash $D/chain1442.sh "$1" "$2" "$3" - "$4" || rc=$?
    say "chain $1 ($2) ended rc $rc"
    [ $rc = 99 ] && exit 99
    [ $first != 0 ] || first=$rc
}
run cC3 L3 $F3 2 run1442b.sh
run cC1 Ls+Lf $F4 2 run1442b.sh
run cC2 La+Lv $F4 2 run1442b.sh
run cH2 H $F8 1 run1442.sh
exit $first
