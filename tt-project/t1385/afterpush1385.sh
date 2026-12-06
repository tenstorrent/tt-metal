#!/bin/bash
# Task 1385: after `ttp push --detach` of the tested head, wait for the push to land, then post the
# `landed:` notes and the two notes to sulphur (one per commit), file o497 progress and keep the evidence.
#   ttp detach after1385 --idle-ok "waits on the push queue and its checks" -- bash afterpush1385.sh <push marker> <run dir>
# Exit 0: landed and posted. 4: the push ended without landing (nothing posted). 5: landed, a post failed.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/harness/bin/ttp
D=$ROOT/tt-project/t1385; W=$ROOT/tt-project/worktrees/t1385; EV=$D/evidence
marker=$1; RUN=$2
S1="minimax_h3: the ErosMax 8 + 3 start-frame recipe sends its prompt as text alone at every length and size"
S2="minimax_h3: the Mystic two-pass 8+3 start-frame job at 1344x768 sends its prompt as text alone"
mkdir -p $EV; cd $W || exit 4
while :; do $T push --result "$marker" --pushed > /dev/null 2>&1; r=$?; [ $r = 1 ] || break; sleep 20; done
if [ $r != 0 ]; then $T push --result "$marker" 2>&1 | tail -12; echo "the push ended without landing (rc=$r)"; exit 4; fi
git fetch -q origin ltx-rt
d1=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$S1" | head -1 | cut -d' ' -f1)
d2=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$S2" | head -1 | cut -d' ' -f1)
[ -n "$d1" ] && [ -n "$d2" ] || { echo "pushed, but the two subjects are not on ltx-rt"; exit 4; }
now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "d1 $d1 d2 $d2 landed $now tip $(git rev-parse origin/ltx-rt)" > $EV/landed.txt
cp /home/smarton/fasth3/data/t1385/out/z2/SPOT.txt $EV/head-z2-SPOT.txt
cp /home/smarton/fasth3/data/t1385/out/z3/SPOT.txt $EV/head-z3-SPOT.txt
bad=0
post() { # <key> <command...>: once only, recorded in posted.txt
  k=$1; shift; grep -qx "$k" $EV/posted.txt 2>/dev/null && return 0
  if "$@"; then echo "$k" >> $EV/posted.txt; else echo "post $k failed"; bad=1; fi
}
L=https://github.com/tenstorrent/tt-metal/commit
post landed-d1 $T note "landed: ${d1:0:12} $L/${d1:0:12} ErosMax (v1t) start-picture two-pass 8 + 3 job sends its prompt as text alone at every length and size when the key is unset (task #1385; head test blx04 job 198 on ef206bbfd4a5: 5 of 5 clips equal the expected clips by hash; MINIMAX_H3_PROMPT_KEYFRAMES=1 puts the frame back)"
post landed-d2 $T note "landed: ${d2:0:12} $L/${d2:0:12} Mystic 0.25 (v1tm025) start-picture two-pass 8 + 3 job at 1344x768 sends its prompt as text alone when the key is unset; every other size keeps the frame in the prompt (task #1385; head test blx04 job 199 on ef206bbfd4a5: 4 of 4 clips equal the expected clips by hash; MINIMAX_H3_PROMPT_KEYFRAMES=1 puts the frame back)"
n1=$(sed "s#{D1}#${d1:0:12}#; s#{J2}#198#" $D/notes/sulphur-d1.txt)
n2=$(sed "s#{D2}#${d2:0:12}#; s#{J3}#199#" $D/notes/sulphur-d2.txt)
[ ${#n1} -lt 3950 ] && [ ${#n2} -lt 3950 ] || { echo "a note to sulphur is too long"; bad=1; }
post sulphur-d1 $T note --reply 1261d57c3d748af4 "$n1" > $EV/sulphur-d1.out 2>&1
post sulphur-d2 $T note --reply 1261d57c3d748af4 "$n2" > $EV/sulphur-d2.out 2>&1
post o497 $T obligation progress o497 "task #1385: ErosMax 8+3 start-picture text-only default at every shape landed as $L/${d1:0:12}, Mystic at 1344x768 as $L/${d2:0:12} ($now); head tests blx04 jobs 198 and 199; open: the 4+3 and first+last recipes wait for task #1380's motion rows"
$T progress report result --key t1385-land "landed ${d1:0:12} and ${d2:0:12} at $now" > /dev/null 2>&1 || true
echo "landed ${d1:0:12} ${d2:0:12} at $now"; cat $EV/posted.txt
[ $bad = 0 ] || exit 5
