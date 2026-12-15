#!/bin/bash
# free1841.sh [wait]: the free note to Quad for yyz2-d26u08, once arm A's render has ended.
# The coordinator's 22:39 PST 12-14 update (Quad's note fc83d75a05794df0, data: the box lost chip 46:00.0 in a reset
# and needs a power cycle, "which we will not run while your renders live"): "The minute your render has ended and its
# files are off the box, check that no ref1917.py process of ours still runs there (pgrep -u smarton -f ref1917), then
# send Quad the free note ... If a ref1917.py run is still there, say so in a note that starts ROWS flash voice
# authors, times: and the coordinator handles it."
# It reads the box (one ssh), and only when the job has ended with its DONE file: copies the result files off the box
# (the list of finish1841.sh, DONE last), looks for a ref1917.py run, and sends one of the two notes, once (markers
# free.sent / free.held beside the data). A job that is gone without DONE sends nothing: the task restarts it from the
# last saved forward. It never touches a process on the box.
# Exit: 0 a note is sent (now or before), 1 the render still runs, 4 no answer from the box, 5 the job is gone
# without DONE, 3 a copy failed, 8 a note was not sent.
# `wait`: one look every 3 minutes until a note is sent or the epoch END (default 06:00 PST 12-15) has come.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; ttp=$P/harness/bin/ttp
D=/home/smarton/fasth3/data/flash-voice-authors; F=$D/full
A=yyz2-d26u08; RA=/home/smarton/fasth3-t1841; AO=$RA/ref-voice-s42
QUAD=fc83d75a05794df0
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
pst() { TZ=America/Los_Angeles date ${1:+-d @$1} '+%H:%M PST %m-%d'; }
say() { echo "[free1841 $(pst)] $*"; }
# the box's state in one ssh, read only: the two process lists are only read (for the note), no pid of them is signalled
RQ="cd $RA 2> /dev/null || exit 9; p=\$(cat detach/upd1841.pid 2> /dev/null)
test -n \"\$p\" && test -d /proc/\$p && echo job=alive || echo job=gone
echo uprc=\$(cat detach/upd1841.rc 2> /dev/null)
test -e $AO/DONE && echo done=\$(stat -c %Y $AO/DONE) || echo done=0
echo mine=\$(pgrep -u smarton -f 'ref184[1]' | tr '\n' ' ')
echo other=\$(pgrep -u smarton -f 'ref191[7]' | tr '\n' ' ')
echo ok=1"
look() { q=$(timeout 40 $SSH $A "$RQ" 2> /dev/null); }
v() { echo "$q" | sed -n "s/^$1=//p" | head -n 1 | sed 's/ *$//'; }
once() {
  [ -e $D/free.sent ] && { say "the free note went out before: $(head -n 1 $D/free.sent)"; return 0; }
  [ -e $D/free.held ] && { say "the still-there note went out before: $(head -n 1 $D/free.held)"; return 0; }
  look; [ "$(v ok)" = 1 ] || { say "no answer from $A"; return 4; }
  [ "$(v job)" = gone ] && [ -z "$(v mine)" ] || { say "the render still runs on $A (job $(v job), ref1841.py pids: $(v mine))"; return 1; }
  [ "$(v done)" != 0 ] || { say "the job on $A is gone without DONE (rc '$(v uprc)'): nothing is sent, it is restarted from the last saved forward"; return 5; }
  local ended; ended=$(v done); mkdir -p $F; cd $P
  $ttp copy -- rsync -a --partial --timeout=300 -e "$SSH" --include='authors-export.mp4' --include='*.json' --include='*.jsonl' \
    --include='run.log' --include='final-*.pt' --include='noise-*.pt' --include='forward0?.pt' --include='frames/' \
    --include='frames/0000.png' --include='frames/0008.png' --include='frames/0024.png' --include='frames/0120.png' \
    --include='frames/0242.png' --exclude='*' $A:$AO/ $F/ || { say "the copy from $A failed"; return 3; }
  $ttp copy -- rsync -a --timeout=120 -e "$SSH" --include='DONE' --exclude='*' $A:$AO/ $F/ || { say "the copy of DONE failed"; return 3; }
  [ -e $F/DONE ] && [ -s $F/forward05.pt ] || { say "DONE or forward05.pt is not in $F after the copy"; return 3; }
  [ -s $F/authors-export.mp4 ] || say "note: no authors-export.mp4 in $F (the export failed? finish1841.sh says what to do)"
  # a fresh look right before the note: a ref1917.py run of ours, or a new ref1841.py run, keeps the box
  look; [ "$(v ok)" = 1 ] || { say "no answer from $A before the note"; return 4; }
  [ -z "$(v mine)" ] && [ "$(v job)" = gone ] || { say "a ref1841.py run is on $A again: no note"; return 1; }
  if [ -n "$(v other)" ]; then
    $ttp note "ROWS flash voice authors, times: the render of task 1841 on $A ended $(pst $ended) and its files are off the box, but a ref1917.py run of ours is still there (pid $(v other)): no free note to Quad (reply to $QUAD) is sent, that is the coordinator's once that run ends." || { say "the still-there note was not sent"; return 8; }
    echo "$(pst): ref1917.py pid $(v other) still there; the render ended $(pst $ended)" > $D/free.held
    say "a ref1917.py run is still there (pid $(v other)): the ROWS note is sent, no free note"; return 0
  fi
  $ttp note --reply $QUAD "$(pst): FastH3's renders on $A have ended (the last one at $(pst $ended)) and their files are off the box: the box is free for its power cycle. Thank you for holding it. [Authored by AI]" || { say "the free note was not sent"; return 8; }
  echo "$(pst): free note sent to Quad (reply to $QUAD); the render ended $(pst $ended)" > $D/free.sent
  $ttp note "the render of task 1841 on $A ended $(pst $ended), its files are off the box and no ref1917.py run of ours is left there: the free note went to Quad (reply to $QUAD) at $(pst)" > /dev/null 2>&1
  say "the free note is sent"; return 0
}
if [ "${1:-}" != wait ]; then once; exit $?; fi
END=${END:-1797343200}; last=""; hard=0
while :; do
  out=$(once 2>&1); rc=$?
  [ "$rc" = "$last" ] || echo "$out"; last=$rc
  [ $rc = 0 ] && exit 0
  case $rc in 3|8) hard=$((hard + 1)); [ $hard -ge 5 ] && { say "gave up after $hard failed tries (rc $rc)"; exit $rc; } ;; esac
  [ "$(date +%s)" -lt "$END" ] || { say "the end time has come with rc $rc: no note sent"; exit $rc; }
  sleep 180
done
