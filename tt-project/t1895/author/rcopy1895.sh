#!/bin/bash
# rcopy1895.sh CASE HOST   project host, light: carry the authors' fp32 clip R of one author control to the rows rig in
# steps that survive a cut route, then hand over to the unchanged calib1895c.sh watch (the calibration recipe, its box
# run, pull, note and o937 line are not touched). Written 12:20 PST 12-16 after four whole-stream copies of ex2-s45
# were cut while yyz2-c21u08's ssh route dropped (calwatch3.log of run 7711).
#   leg 1: HOST -> project host ($D/R/CASE), rsync --partial, checked against R.sha256 (243 frames, export, record)
#   leg 2: project host -> rig ($K/author/CASE/R), rsync --partial, checked there, then COPIED (the mark calib1895c.sh reads)
# The rig is read only after one read (30 s connect timeout, one retry, in shim1895/ssh) gave rc 0; any other rc is logged and the next read comes no
# sooner than 10 minutes later (box note of 11:55 PST 12-16). No reset, kill, tunnel or key on any box; our folders only.
set -uo pipefail
C=$1; H=$2
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; D=/home/smarton/fasth3/data/t1895-author
T=/mnt/raid/smarton/fasth3-t1895; K=/mnt/raid/smarton/fasth3-c21u08/t1895; ROWS=yyz2-c21u08; TTP=$R/tt-project/harness/bin/ttp
sc=${C%-s*}; s=${C#*-s}; SRC=$T/ref-$sc-s$s; DST=$K/author/$C; L=$D/R/$C; ROW=$D/rows/$C
SSHO="-o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
# Every ssh of this helper and of what it starts (calib1895c.sh watch too) goes through shim1895/ssh: after a read of
# the rig that got no answer, no call to it leaves this host for 10 min.
export PATH=$X/shim1895:$PATH
say() { echo "[rcopy1895 $(date -u +%FT%TZ)] $*"; }
rig="not read yet"; last=$(date +%s)
rig_up() {  # one read of the rig
  # 12:47 PST 12-16: a login takes about 11 s over the relayed route; the shim reads with a 30 s connect timeout and
  # one retry, and this call follows it on the shared connection (the old `timeout 15` cut the second login at 12:49 PST)
  local rc; timeout 160 ssh -o BatchMode=yes -o ConnectTimeout=30 $ROWS true < /dev/null; rc=$?
  if [ $rc = 0 ]; then rig="answered at $(TZ=America/Los_Angeles date '+%H:%M PST')"
  else rig="no answer at $(TZ=America/Los_Angeles date '+%H:%M PST') (rc $rc)"; say "$ROWS: $rig: next read no sooner than 10 min later"; fi
  return $rc
}
down() { touch $L/.rigdown; }   # the time of the last read that failed
prog() {  # a line of evidence about every 100 min (o937 wants one every 2 h)
  local now line; now=$(date +%s); [ $((now - last)) -ge 6000 ] || return 0; last=$now
  line="t1895 author control $C at $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'): the authors' fp32 clip R is done on $H; $(ls $L/frames 2>/dev/null | wc -l) of 243 frames are on the project host ($([ -e $L/VERIFIED ] && echo 'the copy matches R.sha256' || echo 'the copy still runs')); rows rig $ROWS: $rig; its D-R calibration has not run yet. No A-R figure before the freeze over all six; no verdict of ours."
  say "$line"
  timeout 90 $TTP obligation progress o937 "$line" > /dev/null 2>&1 || say "the o937 progress line was not recorded"
  timeout 90 $TTP note "$line" > /dev/null 2>&1 || say "the note was not posted"
}
mkdir -p $L $ROW; n=0
say "start: $C from $H"
while [ $n -lt 80 ]; do
  n=$((n + 1)); prog
  [ -e $ROW/eps.json ] && { say "$C: eps.json is on the project host: done"; exit 0; }
  [ -e $ROW/FAILED ] && { say "$C: calib1895c.sh says FAILED: $(cut -c1-300 $ROW/FAILED)"; exit 6; }
  if [ ! -e $L/VERIFIED ]; then
    say "$C: leg 1, $H -> project host ($(ls $L/frames 2>/dev/null | wc -l) of 243 frames here)"
    timeout 3000 rsync -a --partial --timeout=120 -e "ssh $SSHO" $H:$SRC/R.sha256 $H:$SRC/record.json $H:$SRC/authors-export.mp4 $H:$SRC/frames $L/ < /dev/null; rc=$?
    if [ $rc = 0 ] && (cd $L && sha256sum -c --quiet R.sha256) && [ "$(ls $L/frames/*.png | wc -l)" = 243 ] && [ "$(wc -l < $L/R.sha256)" = 245 ]; then
      touch $L/VERIFIED; say "$C: leg 1 done: R on the project host matches R.sha256 (245 lines, export sha256 $(grep ' authors-export.mp4$' $L/R.sha256 | cut -c1-16))"
    else
      say "$C: leg 1 not through (rsync rc $rc, $(ls $L/frames 2>/dev/null | wc -l) of 243 frames here): next try in 5 min"; sleep 300; continue
    fi
  fi
  if [ -e $L/.rigdown ] && [ $(( $(date +%s) - $(stat -c %Y $L/.rigdown) )) -lt 600 ]; then sleep 120; continue; fi
  rig_up || { down; sleep 600; continue; }
  st=$(ssh $SSHO $ROWS "if [ -e $DST/eps.json ] || [ -e $DST/BOXFAILED ]; then echo box; elif [ -e $DST/box.lock ] && ! flock -n $DST/box.lock true; then echo box; elif [ -e $DST/R/COPIED ]; then echo copied; else command -v rsync > /dev/null && echo rsync || echo tar; fi" < /dev/null) || { rig="cut during a read at $(TZ=America/Los_Angeles date '+%H:%M PST')"; say "$ROWS: $rig"; down; sleep 600; continue; }
  if [ "$st" = rsync ] || [ "$st" = tar ]; then
    say "$C: leg 2, project host -> $ROWS:$DST/R by $st"
    if [ $st = rsync ]; then
      ssh $SSHO $ROWS "mkdir -p $DST/R" < /dev/null &&
        timeout 3000 rsync -a --partial --timeout=120 -e "ssh $SSHO" $L/R.sha256 $L/record.json $L/authors-export.mp4 $L/frames $ROWS:$DST/R/ < /dev/null; rc=$?
    else
      tar -C $L -cf - R.sha256 record.json authors-export.mp4 frames | timeout 3000 ssh $SSHO $ROWS "mkdir -p $DST/R && tar -C $DST/R -xf -"; rc=$?
    fi
    [ $rc = 0 ] || { rig="leg 2 cut at $(TZ=America/Los_Angeles date '+%H:%M PST') (rc $rc)"; say "$ROWS: $rig"; down; sleep 600; continue; }
    ssh $SSHO $ROWS "cd $DST/R && sha256sum -c --quiet R.sha256 && [ \"\$(ls frames/*.png | wc -l)\" = 243 ] && touch COPIED" < /dev/null ||
      { rig="the copy there did not pass R.sha256 at $(TZ=America/Los_Angeles date '+%H:%M PST') (or the read was cut)"; say "$ROWS: $rig"; down; sleep 600; continue; }
    say "$C: leg 2 done: R on $ROWS matches R.sha256, COPIED set"
  fi
  say "$C: calib1895c.sh watch takes over ($st)"
  timeout 900 bash $X/calib1895c.sh watch "$C:$H" < /dev/null; rc=$?
  [ -e $ROW/eps.json ] && { say "$C: eps.json is on the project host: done"; exit 0; }
  [ -e $ROW/FAILED ] && { say "$C: calib1895c.sh says FAILED: $(cut -c1-300 $ROW/FAILED)"; exit 6; }
  rig="the watch ended at $(TZ=America/Los_Angeles date '+%H:%M PST') (rc $rc) without eps.json"; say "$C: $rig: next look in 10 min"; down; sleep 600
done
say "$C: no eps.json after $n looks"; exit 75
