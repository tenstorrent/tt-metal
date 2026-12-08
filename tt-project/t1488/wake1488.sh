#!/bin/bash
# Task 1488's wait, model-free and read-only: exit 0 when there is work for a worker, 1 while there is none.
# Work: the chain driver is gone with no result, the device chain on head bd5a77207f8c ended with a pair that is not byte-identical (or missing), or the
# chain is done and the Flash port is on origin/ltx-rt (the landing can start).
R=/home/smarton/fasth3/data/t1488/RESULT.txt
ROOT=/home/smarton/fasth3/tt-metal
R15=/home/smarton/fasth3/data/t1488/RESULT15.txt
WAIT="t1488: waits on the Flash port on origin/ltx-rt, on GitHub from blx04 and on a VBench scoring route"
done_() { [ "$(tail -1 "$R" 2>/dev/null)" = "CHAIN1488 DONE" ] && grep -q "^CHAIN (head bd5a77207f8c" "$R"; }
if ! done_; then
  pid=$(cat "$ROOT/tt-project/t1488/chain1488.pid" 2>/dev/null)
  if [ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "chain1488.sh "; then echo "$WAIT"; exit 1; fi
  done_ || { echo "t1488: the chain driver is gone with no result: relaunch it (the same command adopts its jobs)"; exit 0; }
fi
grep -q "TOTAL ON vs LB1474: 3 clips in both, frames and audio byte-identical in 3" "$R" \
    && grep -q "TOTAL OFF vs D1474: 3 clips in both, frames and audio byte-identical in 3" "$R" \
    && grep -q "TOTAL HEAD vs BASE: 2 clips in both, frames and audio byte-identical in 2" "$R" \
    || { echo "t1488: the chain ended, its pairs need a read"; exit 0; }
# The checks of a land head (run folder recorded by run 5596 or land1488.sh) that failed need a read.
LS=/home/smarton/fasth3/data/t1488/land
for st in 10s 15s; do
  CR=$(cat $LS/checks-$st.run 2>/dev/null)
  if [ -n "$CR" ] && [ -s "$CR/checks.rc" ] && [ "$(cat "$CR/checks.rc")" != 0 ] && [ ! -e $LS/checks-$st.read ]; then
    echo "t1488: the checks of the $st land head failed, their log needs a read"; exit 0
  fi
done
# The landing (land1488.sh): the Flash port on origin/ltx-rt (the local ref first: no network call before it is
# there) and GitHub answering from blx04. Not once both cells are landed.
if [ ! -s $LS/landed-15s.sha ] \
    && git -C "$ROOT" cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py 2>/dev/null \
    && timeout 40 git -C "$ROOT" ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1; then
  echo "t1488: the Flash port is on origin/ltx-rt and GitHub answers, the landing can start"; exit 0
fi
# The second chain (chain1488c.sh, the 15 s first + last arms on head 59c3debd2a7d): work when it ended and no
# worker has read it yet (the reader touches READ15 beside it), or when its driver is gone with no result.
if [ "$(tail -1 "$R15" 2>/dev/null)" = "CHAIN1488C DONE" ]; then
  [ -e /home/smarton/fasth3/data/t1488/READ15 ] || { echo "t1488: the 15 s arms ended, their rows need a read"; exit 0; }
else
  pid=$(cat "$ROOT/tt-project/t1488/chain1488c.pid" 2>/dev/null)
  if [ -z "$pid" ] || ! tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "chain1488c.sh "; then
    [ "$(tail -1 "$R15" 2>/dev/null)" = "CHAIN1488C DONE" ] \
        || { echo "t1488: the second chain driver is gone with no result: relaunch it (the same command adopts its jobs)"; exit 0; }
  fi
fi
# The 15 s spread arm (chain1488d.sh, one blx04 job, then post1488d.sh's CPU picture rows of LD15 against OFF15):
# work when the rows ended and no worker has read them yet (the reader touches READ15S), or when a driver of the
# two is gone with no result.
R15S=/home/smarton/fasth3/data/t1488/RESULT15S.txt; PRC=$ROOT/tt-project/state/runs/5586/post1488d.rc
if [ ! -e /home/smarton/fasth3/data/t1488/READ15S ]; then
  if [ -e "$PRC" ]; then echo "t1488: the 15 s spread arm's picture rows ended, they need a read"; exit 0; fi
  if [ "$(tail -1 "$R15S" 2>/dev/null)" != "CHAIN1488D DONE" ]; then
    pid=$(cat "$ROOT/tt-project/t1488/chain1488d.pid" 2>/dev/null)
    if [ -z "$pid" ] || ! tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "chain1488d.sh "; then
      [ "$(tail -1 "$R15S" 2>/dev/null)" = "CHAIN1488D DONE" ] \
          || { echo "t1488: the spread arm's chain driver is gone with no result: relaunch it (the same command adopts its job)"; exit 0; }
    fi
  fi
fi
# The 15 s picture rows (qual1488.sh, CPU) and the VBench list (vbwait1488.sh, starts when a scoring route is up):
# work when one ended and no worker has read it yet (the reader touches READ15Q / READVB).
QRC=$ROOT/tt-project/state/runs/5578/qual1488.rc
if [ -e "$QRC" ] && [ ! -e /home/smarton/fasth3/data/t1488/READ15Q ]; then echo "t1488: the 15 s picture rows ended, they need a read"; exit 0; fi
VRC=$ROOT/tt-project/state/runs/5578/vbwait1488.rc
if [ -e "$VRC" ] && [ ! -e /home/smarton/fasth3/data/t1488/READVB ]; then echo "t1488: the VBench list ended, its rows need a read"; exit 0; fi
echo "$WAIT"; exit 1
