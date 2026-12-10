#!/bin/bash
# Task 1495: the model-free steps around Quad's power cycle of yyz2-d26u08 (Quad's note a4f21dec9e011457, the
# coordinator's update of 05:58 EST 12-10). Arm W's render (job bean1495wr3) was asked to stop at its piece boundary by
# its own stop file at 06:03 EST 12-10; hold-yyz2-d26u08 in the data folder keeps both chains off the box.
# Probes (read-only on the box; one fixed line while not yet; 0 = the wait is over, whatever the outcome; 1 = not yet):
#   stopped     no ssh: the job has left the box (left= in W/go.state), or something asks for a look
#   back        one ssh: the box answers with a boot time after the stop and has been up for 10 minutes
#   restarted   no ssh: a later job of arm W has started, or 60 minutes have passed since the hold went away
# Steps after a probe (0 = go on to the next wait; anything else wakes a model run with the output; safe to run twice):
#   free        checks the saved state (on blx04, equal by sha256) and that no process of task 1495 is left on the
#               box, then sends the second reply to Quad's note, once
#   resume      checks the box and the saved state again, then lifts hold-yyz2-d26u08: the waiting chain
#               (loop1495.sh W) starts the render again from its saved forwards
#   running     confirms the new job and records it
# Kills nothing and writes nothing on the box. Each step adds its line to W/cycle.md (for NOTES.md).
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
DA=${T1495_DATA:-/home/smarton/fasth3/data/t1495}; D=$DA/W; ST=$D/go.state
B=yyz2-d26u08; T=/home/smarton/fasth3-d26u08/cpu1495; JOB=bean1495wr3; QNOTE=a4f21dec9e011457
STOP_EPOCH=1796900617                                # the box's clock when the stop file was written (06:03 EST 12-10)
LATE1=$(date -d '2026-12-10 09:15:00 -0500' +%s)     # the piece should end about 07:45 EST
LATE2=$(date -d '2026-12-10 12:00:00 -0500' +%s)     # no power cycle seen by then: a look at Quad's notes
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
est() { TZ=America/Toronto date ${1:+-d @$1} +'%H:%M EST %m-%d'; }
say() { echo "[cycle1495 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*" | tee -a "$D/go.log"; }
md() { echo "- $(est): $*" >> "$D/cycle.md"; }
alive() { local p; p=$(cat "$D/chain.pid" 2> /dev/null); [ -n "$p" ] && kill -0 "$p" 2> /dev/null; }
started() { grep '^started=' "$ST" 2> /dev/null | tail -n 1; }

box_look() {  # one line: BT <boot epoch> NOW <epoch> WHOLE <0|1> P2 <saved forwards of pass 2> SHA <of fwd.sha256> CHECK <0|1|->
  timeout 150 $SSH $B bash -s -- "$T" "${1:-}" << 'EOF' 2> /dev/null
t=$1; o=$t/out-W; w=0; s=-; c=-
bt=$(awk '/^btime/ {print $2}' /proc/stat)
[ -e "$t/setup.ok" ] && [ -s "$t/MANIFEST.sha256" ] && [ -d "$t/models" ] && [ -d "$t/venv" ] && [ -s "$o/p2-fwd-1.npy" ] && [ -s "$o/p2-fwd-1.json" ] && w=1
n=$(ls "$o"/p2-fwd-*.npy 2> /dev/null | wc -l)
if [ "$2" = sha ] && [ -s "$o/fwd.sha256" ]; then
  s=$(sha256sum < "$o/fwd.sha256" | cut -c1-64)
  if (cd "$o" && nice -n 19 sha256sum -c --quiet fwd.sha256 > /dev/null 2>&1); then c=1; else c=0; fi
fi
echo "BT $bt NOW $(date +%s) WHOLE $w P2 $n SHA $s CHECK $c"
EOF
}

box_procs() {  # line 1 "LOOKED <epoch>", then our processes there that name task 1495's folder or scripts
  timeout 60 $SSH $B bash -s << 'EOF' 2> /dev/null
echo "LOOKED $(date +%s)"
me=$(id -u)
for d in /proc/[0-9]*; do  # a listing only: nothing here is signalled
  [ "$(stat -c %u "$d" 2> /dev/null)" = "$me" ] && [ "${d#/proc/}" != "$$" ] || continue
  c=$(tr '\0\n' '  ' < "$d/cmdline" 2> /dev/null)
  case "$c" in *cpu1495* | *job1495* | *ref1495* | *watchdog1495*) echo "${d#/proc/} ${c:0:170}" ;; esac
done
for p in 2765770 2765771 2982767 2982760; do
  if [ -d /proc/$p ] && [ "$(stat -c %u /proc/$p 2> /dev/null)" = "$me" ]; then echo "$p is still there (a pid of job bean1495wr3)"; fi
done
exit 0
EOF
}

case "${1:-}" in
stopped)
  l=$(grep "^left=.* $B $JOB rc " "$ST" 2> /dev/null | tail -n 1)
  [ -z "$l" ] || { echo "task 1495: job $JOB of arm W has left $B ($l)"; exit 0; }
  for f in FAILED EXIT; do [ ! -e "$D/$f" ] || { echo "task 1495: W/$f is there before the job left"; exit 0; }; done
  alive || { echo "task 1495: the chain of arm W is not running"; exit 0; }
  [ "$(date +%s)" -lt "$LATE1" ] || { echo "task 1495: the piece of arm W has not ended by 09:15 EST 12-10"; exit 0; }
  echo "task 1495: waits for arm W's piece to end on $B (its stop file is set; left= in $ST)"; exit 1 ;;

free)
  if [ -e "$D/quad-free.sent" ]; then echo "the second reply to Quad went out already: $(cat "$D/quad-free.sent")"; exit 0; fi
  l=$(grep "^left=.* $B $JOB rc " "$ST" 2> /dev/null | tail -n 1)
  [ -n "$l" ] || { echo "no left= line of $JOB in $ST (W/FAILED, W/EXIT, a dead chain or the 09:15 EST limit ended the wait): a look is needed; no reply sent to Quad"; tail -n 5 "$D/go.log" | cut -c1-300; exit 3; }
  case "$l" in *" rc 75") ;; *) echo "job $JOB did not end on its stop file ($l): a look is needed; no reply sent to Quad"; exit 3 ;; esac
  f=$(sed -n "s/^fetched.$JOB=//p" "$ST" | tail -n 1)
  case "$f" in *"(p1 8, p2 2)"*"sha256 equal"*) ;; *) echo "the saved forwards are not on blx04 as expected (p1 8, p2 2, sha256 equal): ${f:-no fetched line}; no reply sent to Quad"; exit 3 ;; esac
  (cd "$D/state" && [ -s p2-fwd-1.npy ] && nice -n 19 sha256sum -c --quiet fwd.sha256) > "$D/cycle-state-check.txt" 2>&1 ||
    { echo "the copy in $D/state does not match its fwd.sha256: $(head -n 3 "$D/cycle-state-check.txt" | tr '\n' ' '); no reply sent to Quad"; exit 3; }
  pr=; left=x
  for i in 1 2 3; do
    pr=$(box_procs); echo "$pr" > "$D/cycle-procs.txt"
    case "$pr" in LOOKED*) left=$(echo "$pr" | sed 1d | grep -c .); [ "$left" != 0 ] || break ;; *) left=x ;; esac
    [ $i = 3 ] || sleep 30
  done
  [ "$left" != x ] || { echo "$B did not answer the process look in 3 tries: no reply sent to Quad"; exit 4; }
  [ "$left" = 0 ] || { echo "$left processes of task 1495 are still on $B: no reply sent to Quad"; echo "$pr" | sed 1d | head -n 6; exit 4; }
  now=$(est)
  "$TTP" note --reply $QNOTE "FastH3 task 1495: $B is free of our processes as of $now. Arm W's CPU render stopped at its piece boundary by its own stop file; its 10 saved forwards are copied to blx04 and equal by sha256, and the process list on the box shows nothing of task 1495 under our user. The power cycle can go ahead from our side. Nothing of ours starts on the box until it is back: our own hold file keeps both render chains off it, and we lift it only once the box answers ssh again after the cycle (or on your note), then start the same render again from its saved state, CPU cores only at nice 19. Our folder $T stays on disk; no other file or process on the box was touched. [Authored by AI]" > "$D/quad-free.txt" 2>&1; rc=$?
  [ $rc = 0 ] || { echo "the second reply to Quad's note $QNOTE failed (rc $rc): $(tail -n 2 "$D/quad-free.txt" | cut -c1-300)"; exit 5; }
  echo "$now; $(head -n 2 "$D/quad-free.txt" | tr '\n' ' ' | cut -c1-200)" > "$D/quad-free.sent"
  say "job $JOB left ($l); state whole on blx04 ($f); no process of task 1495 on $B; the second reply to Quad's note $QNOTE is sent"
  md "arm W's job $JOB had left $B (go.state: $l); saved forwards on blx04: $f; no process of task 1495 on the box; second reply to Quad's note $QNOTE sent"
  "$TTP" note "task 1495: arm W stopped at its piece boundary on $B ($l); 10 forwards saved and on blx04 (sha256 equal), no process of ours on the box; Quad told at $now that the box is free for the power cycle. The hold file stays until the box is back." > /dev/null 2>&1
  "$TTP" obligation progress o569 "arm W stopped at its piece boundary for Quad's power cycle of $B at $now: p1 8/8 and p2 2/3 forwards saved, on blx04 and equal by sha256; it restarts from them when the box is back" > /dev/null 2>&1
  exit 0 ;;

back)
  [ "$(date +%s)" -lt "$LATE2" ] || { echo "task 1495: no power cycle of $B seen by 12:00 EST 12-10: a look at Quad's notes is needed"; exit 0; }
  o=$(box_look); echo "$(date +%s) ${o:-no answer}" > "$D/cycle-back.txt"
  set -- $o
  if [ "${1:-}" = BT ] && [ "$2" -gt "$STOP_EPOCH" ] 2> /dev/null && [ $(($4 - $2)) -ge 600 ]; then
    echo "task 1495: $B is back from the power cycle (booted $(est "$2")); our folder whole: $6"; exit 0
  fi
  echo "task 1495: waits for $B to come back from Quad's power cycle (an ssh answer, a boot time after the stop, up 10 minutes)"; exit 1 ;;

resume)
  if [ -e "$D/cycle-resume.at" ] && [ ! -e "$DA/hold-$B" ]; then echo "the hold was lifted already ($(est "$(tr -dc 0-9 < "$D/cycle-resume.at")"))"; exit 0; fi
  o=$(box_look sha); echo "$(date +%s) ${o:-no answer}" > "$D/cycle-resume.txt"
  set -- $o
  [ "${1:-}" = BT ] || { echo "$B did not answer the look before the restart: the hold stays"; exit 3; }
  [ "$2" -gt "$STOP_EPOCH" ] 2> /dev/null || { echo "$B has not been power-cycled (booted $(est "$2"), before the stop): the hold stays; read Quad's replies to note $QNOTE"; exit 3; }
  [ "$6" = 1 ] && [ "$8" = 2 ] || { echo "our folder on $B is not whole after the cycle ($o): the hold stays"; exit 3; }
  ls=$(sha256sum < "$D/state/fwd.sha256" | cut -c1-64)
  [ "${10}" = "$ls" ] && [ "${12}" = 1 ] || { echo "the saved forwards on $B do not match blx04's copy after the cycle ($o; blx04's fwd.sha256 $ls): the hold stays"; exit 3; }
  alive || { echo "the chain of arm W is not running: the hold stays; launch it again (NOTES.md, 'Launch line (arm W)'), then remove $DA/hold-$B"; exit 4; }
  [ ! -e "$DA/hold-$B" ] || mv "$DA/hold-$B" "$D/hold-$B.lifted"
  date +%s > "$D/cycle-resume.at"
  say "$B is back (booted $(est "$2")), our folder whole, the saved forwards equal to blx04's copy by sha256: hold-$B lifted (kept as $D/hold-$B.lifted); the waiting chain starts arm W again from pass 2 forward 3 of 3"
  md "$B was back from the power cycle (booted $(est "$2")); folder whole, saved forwards equal by sha256; hold-$B lifted so the chain starts arm W again from pass 2 forward 3 of 3"
  "$TTP" note "task 1495: $B is back from Quad's power cycle (booted $(est "$2")); our folder is whole and the saved forwards equal blx04's copy, so the hold file is lifted: the waiting chain starts arm W again from pass 2 forward 3 of 3 (same settings, nice 19)." > /dev/null 2>&1
  exit 0 ;;

restarted)
  s=$(started)
  case "$s" in "" | *" $JOB") ;; *) echo "task 1495: arm W runs again ($s)"; exit 0 ;; esac
  for f in FAILED EXIT; do [ ! -e "$D/$f" ] || { echo "task 1495: W/$f is there before a new job started"; exit 0; }; done
  alive || { echo "task 1495: the chain of arm W is not running"; exit 0; }
  at=$(cat "$D/cycle-resume.at" 2> /dev/null | tr -dc 0-9)
  [ -n "$at" ] && [ $(($(date +%s) - at)) -lt 3600 ] || { echo "task 1495: no new job of arm W 60 minutes after the hold was lifted"; exit 0; }
  echo "task 1495: waits for the chain to start arm W again on $B (it looks every 4 minutes)"; exit 1 ;;

running)
  s=$(started)
  case "$s" in "" | *" $JOB") echo "arm W has not started again after the hold was lifted: $(tail -n 3 "$D/wait.txt" 2> /dev/null | cut -c1-300 | tr '\n' ' ')"; tail -n 4 "$D/go.log" | cut -c1-300; exit 3 ;; esac
  [ ! -e "$D/cycle-running.noted" ] || exit 0
  md "arm W runs again ($s), from pass 2 forward 3 of 3"
  "$TTP" obligation progress o569 "arm W runs again after Quad's power cycle of $B ($s), from pass 2 forward 3 of 3; its clip is next" > /dev/null 2>&1
  echo "$s" > "$D/cycle-running.noted"
  exit 0 ;;

look)  # for a person or a model run: both read-only looks at the box, nothing sent or changed
  box_look "${2:-}"; box_procs ;;

*) echo "usage: cycle1495.sh stopped|free|back|resume|restarted|running|look [sha]"; exit 2 ;;
esac
