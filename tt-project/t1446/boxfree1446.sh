#!/bin/bash
# task 1446 (the coordinator's update of 12:10 PST 12-07): posts `ROWS flash-cpu box free <alias>` once per box, at once
# when a seed's render has ended there and its clip is safe on blx04. post1446.sh calls it right after the reference's
# one encode (the watcher has fetched the lossless frames by then). It judges nothing and removes nothing: our folder
# stays on the box until the seed's rows are on blx04 too.
#   boxfree1446.sh REFDIR REFCLIP     (REFDIR is /home/smarton/fasth3/data/t1446/ref-<alias>-s<SEED>; another name: no-op)
# Safe to call again: the marker /home/smarton/fasth3/data/t1446/boxfree-<alias>.posted keeps what was posted.
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1446
REFDIR=${1:?REFDIR}; REFCLIP=${2:?REFCLIP}
b=$(basename "$REFDIR")
case "$b" in ref-yyz2-*-s[0-9]*) ;; *) exit 0 ;; esac
SEED=${b##*-s}; A=${b#ref-}; A=${A%-s"$SEED"}
case "$A" in
  yyz2-b20u20) T=/mnt/raid/smarton/fasth3-ref1446 ;;
  yyz2-d30u08 | yyz2-c28u02) T=/home/smarton/fasth3-ref1446 ;;
  *) exit 0 ;;
esac
M=$D/boxfree-$A.posted
[ -e "$M" ] && exit 0
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
say() { echo "[boxfree $(pst)] $*"; }

# the clip is safe on blx04: the render's DONE, all 107 lossless frames and an export that reads back 107 frames
n=$(ls "$REFDIR/frames" 2> /dev/null | grep -c '\.png$')
[ -f "$REFDIR/DONE" ] && [ "$n" = 107 ] && [ -s "$REFCLIP" ] || { say "$A seed $SEED: not safe yet (DONE $([ -f "$REFDIR/DONE" ] && echo 1 || echo 0), $n frames, clip $([ -s "$REFCLIP" ] && echo 1 || echo 0)): no note"; exit 0; }
nf=$(/usr/bin/ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$REFCLIP" 2> /dev/null | tr -d ' ,\n')
[ "$nf" = 107 ] || { say "$A seed $SEED: the export reads back '$nf' frames, not 107: no note"; exit 0; }
sha=$(sha256sum "$REFCLIP" | cut -c1-16)

# no render, guard or job of ours is left on the box (the guard ends within 30 s of the render)
left=""; ok=0
for try in 1 2 3 4 5 6; do
  left=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=20 "$A" \
    "ps -u \$(id -u) -o pid=,args= | grep -E 'ref1446[.]py|guard1446[.]sh|job1446[.]sh' | cut -c1-80; echo read-ok" < /dev/null) || left=""
  if echo "$left" | grep -q '^read-ok$'; then
    left=$(echo "$left" | grep -v '^read-ok$')
    [ -z "$left" ] && { ok=1; break; }
  fi
  sleep 20
done
if [ $ok = 1 ]; then
  proc="no render, guard or job process of task 1446 runs on $A (process list read at $(pst))"
elif [ -n "$left" ]; then
  say "$A seed $SEED: a process of ours still runs there after 2 min: $(echo "$left" | tr '\n' '|'): no note"
  "$TTP" note "t1446: the Flash CPU render of seed $SEED on $A wrote its DONE and its clip is on blx04, but a process of ours still runs on the box at $(pst): $(echo "$left" | tr '\n' '|' | cut -c1-300). No box-free note yet; the next run reads it." > /dev/null 2>&1
  exit 0
else
  proc="the box's process list could not be read over ssh at $(pst); the render wrote its DONE as its last step, so it has ended"
fi
"$TTP" note "ROWS flash-cpu box free $A: the HyperFlow Flash CPU render of seed $SEED has ended there and its clip is safe on blx04 at $(pst): $REFCLIP (107 frames, sha256 $sha...), lossless frames in $REFDIR/frames. $proc. Our folder $A:$T stays (weights, environment, saved forwards; a file copy of the saved forwards may run for a few minutes) until this seed's rows are on blx04 too; then it is removed and its change entry closed." > /dev/null 2>&1 \
  && { date -u +"%F %T UTC" > "$M"; say "$A seed $SEED: box-free note posted"; } || say "$A seed $SEED: ttp note failed; the next call tries again"
exit 0
