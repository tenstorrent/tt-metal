#!/bin/bash
# retry_when probe of t997 from run 3659 on: the Mystic Turbo 0.25 rows and the 20-seed extension of three cells.
#   wait997.sh
# The watchers' rc files are read from wait997.watchers beside this script (lines "<name> <rc file>", names mk10b,
# runx20, postx20, post025): a wake that restarts a watcher under a new name puts the new rc file there.
# Exit 0 (wake) on the first of these that holds and that no wake has handled yet (a wake that handled one writes
# <marks>/judged.<name>, marks = /home/smarton/fasth3/data/t979/m025/post; a restart removes the watcher's mark):
#   mk10b      the mk10b watcher (rerunmk10b.sh) ended with another exit than 0: restart it
#   runx20     the extension's render watcher (runx20.sh) ended with another exit than 0: restart it
#   stage1     post025's stage1.done is there: judge the 12 stage-1 cells
#   ref8       the six ref2va 8-step cells have their fast rows and first-seed motion rows: judge the three with no
#              first result (reference 10 s and 6 s, text 6 s)
#   first      all 20 cells have their fast rows and first-seed motion rows: judge the two 10 s keyframe cells at
#              8 steps (unit mk10b)
#   postx20    the extension's post steps (postx20.sh) ended: the blind look and the three cells' verdicts
#   post025    the re-run's post steps (post025.sh) ended: the second-seed motion rows, or a restart
# Exit 1 while none holds. Read-only; prints one line naming each wait.
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/harness/bin/ttp; K=/home/smarton/fasth3/data/t979/m025/post
wake() { echo "t997 wake: $*"; exit 0; }
rcof() { awk -v n="$1" '$1 == n { print $2 }' $P/t997/wait997.watchers 2> /dev/null | tail -1; }
ended() { # <name>: 0 ended with exit 0, 4 ended otherwise, 1 still runs or not started
  local f; f=$(rcof $1); [ -n "$f" ] || return 1
  $T detach --check "$f" > /dev/null 2>&1; case $? in 0) return 0 ;; 4) return 4 ;; *) return 1 ;; esac
}
ended mk10b; m=$?
[ $m = 4 ] && [ ! -e $K/judged.mk10b ] && wake "the mk10b watcher ended with exit $(cat "$(rcof mk10b)" 2> /dev/null)"
ended runx20; x=$?
[ $x = 4 ] && [ ! -e $K/judged.runx20 ] && wake "the extension's render watcher ended with exit $(cat "$(rcof runx20)" 2> /dev/null)"
[ -s $K/stage1.done ] && [ ! -e $K/judged.stage1 ] && wake "stage 1 is scored: $(cat $K/stage1.done)"
ref8=$($G/python_env/bin/python -I $P/t997/cells025.py left r2v-10s-8 t2v-10s-8 i2v-10s-8 r2v-6s-8 t2v-6s-8 i2v-6s-8 2> /dev/null)
case $ref8 in "0 0 "*) [ -e $K/judged.ref8 ] || wake "the six ref2va 8-step cells have fast rows and first-seed motion rows (left: $ref8)" ;; esac
left=$($G/python_env/bin/python -I $P/t997/cells025.py left 2> /dev/null)
case $left in "0 0 "*) [ -e $K/judged.first ] || wake "all 20 cells have fast rows and first-seed motion rows (left: $left)" ;; esac
ended postx20; p=$?
[ $p != 1 ] && [ ! -e $K/judged.postx20 ] && wake "the extension's post steps ended with exit $(cat "$(rcof postx20)" 2> /dev/null)"
ended post025; q=$?
[ $q != 1 ] && [ ! -e $K/judged.post025 ] && wake "the re-run's post steps ended with exit $(cat "$(rcof post025)" 2> /dev/null)"
echo "t997 waits: mk10b watcher $m, extension renders $x, extension post $p, re-run post $q (0 ended, 1 running), score lines left ${left:-unreadable} (ref2va 8-step cells ${ref8:-unreadable}), stage1.done $([ -s $K/stage1.done ] && echo there || echo not yet)"
exit 1
