#!/bin/bash
# Task 1374's live check, run by the daemon (the waiting hand-off's on_pass_cmd) once the shared exabox connection
# is up again: `submit.sh automove` by hand against the real login node, then one look at the files its remote
# call uses, both inside one hold of the `exabox` lock (two tries). Pass: the run exits 0 in its time, its move
# call was answered, automove.lock and automove.out exist on the login node and it has flock and timeout. On a
# pass the task's hand-off goes to $TTP_RESULT and the exit is 0 (no model run); else exit 1 with the reason,
# which wakes the task. T1374_SKIP_LIVE=1 judges files already in place (the self-test of the judging part).
set -u
ROOT=/home/smarton/fasth3/tt-metal; P=$ROOT/tt-project; X=$P/exabox; CONN=$P/harness/bin/fasth3-exabox-conn
if [ -z "${T1374_O:-}" ]; then
  d=${TTP_NOTE_RUN_DIR:-}; { [ -n "$d" ] && [ -d "$d" ]; } || d=$(mktemp -d); export T1374_O=$d/t1374-live
fi
O=$T1374_O
if [ "${1:-}" = --locked ]; then  # inside the lock: the hand run, then the look
  t0=$(date +%s)
  FH_LOCKED=1 FH_AUTOMOVE_V=1 FH_AUTOMOVE_S=100 timeout -k 5 115 bash $X/submit.sh automove > $O.stdout 2> $O.stderr; echo $? > $O.rc
  echo $(( $(date +%s) - t0 )) > $O.secs
  timeout -k 5 40 $CONN ssh 'cd /data/smarton/fasth3 || exit 3; echo "now $(date +%s)"; for f in automove.lock automove.out; do if [ -e $f ]; then echo "file $f $(stat -c "%s %Y" $f)"; else echo "missing $f"; fi; done; for c in flock timeout; do if command -v $c > /dev/null; then echo "has $c"; else echo "missing $c"; fi; done' > $O.look 2> /dev/null; echo $? > $O.lookrc
  exit 0
fi
show() { local f; for f in rc secs stdout stderr lookrc look; do [ ! -s $O.$f ] || { echo "--- $f"; tail -n 20 $O.$f; }; done; }
judge() {  # sets why: empty for a pass
  local w; why=
  [ "$(cat $O.rc 2>/dev/null)" = 0 ] || { why="submit.sh automove ended with rc $(cat $O.rc 2>/dev/null)"; return; }
  ! grep -q "got no answer\|toolkit sync failed" $O.stderr || { why="a remote call of the run failed or was cut"; return; }
  grep -q "move call was answered" $O.stderr || { why="the run ended before its move call was answered (connection lost?)"; return; }
  [ "$(cat $O.lookrc 2>/dev/null)" = 0 ] || { why="the look at the login node ended with rc $(cat $O.lookrc 2>/dev/null)"; return; }
  for w in "file automove.lock" "file automove.out" "has flock" "has timeout"; do
    grep -q "^$w" $O.look || { why="the login node shows no '$w' line"; return; }
  done
}
cd $ROOT || exit 1
if [ -n "${T1374_SKIP_LIVE:-}" ]; then judge; else
  for try in 1 2; do
    rm -f $O.rc $O.secs $O.stdout $O.stderr $O.lookrc $O.look
    $CONN up > /dev/null 2>&1 || { why="the shared connection is down again: $($CONN status 2>&1 | head -n 1)"; break; }
    TTP_PROJECT=${TTP_PROJECT:-$P} $P/harness/bin/ttp lock --timeout 100 exabox -- bash $P/t1374/live-check.sh --locked; lrc=$?
    if [ $lrc = 0 ]; then judge; else why="the exabox lock gave rc $lrc (75: busy for 100 s)"; fi
    [ -n "$why" ] || break
    echo "try $try: $why"; [ $try = 2 ] || sleep 20
  done
fi
[ -z "$why" ] || { echo "live check FAILED: $why"; show; exit 1; }
now=$(sed -n 's/^now //p' $O.look); lockm=$(awk '$2 == "automove.lock" {print $4}' $O.look); outsz=$(awk '$2 == "automove.out" {print $3}' $O.look)
when=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'); secs=$(cat $O.secs); age=$(( now - lockm ))
head=$(git -C $ROOT log -1 --format=%h -- tt-project/exabox/submit.sh)
echo "live check passed at $when: submit.sh automove rc 0 in $secs s, move call answered; automove.lock touched $age s before the look, automove.out $outsz bytes"
[ -n "${TTP_RESULT:-}" ] || exit 0
python3 - "$TTP_RESULT" "$when" "$secs" "$age" "$outsz" "$head" "$O" <<'EOF'
import json, os, sys
res, when, secs, age, outsz, head, O = sys.argv[1:8]
T = "/home/smarton/fasth3/tt-metal/tt-project/"
r = {
 "status": "done", "outcome": "landed",
 "summary": (
  "Cause: from about 16:07 PST 12-05 the tunnel behind FastH3's shared connection to exabox-login was nearly stalled "
  "while fasth3-exabox-conn still said up, and the remote calls of `submit.sh automove` had no time limit, so the 16:11 "
  "and 16:22 PST runs hung until the schedule's 240 s kill. At 16:32 PST `fasth3-exabox-conn diagnose` said 'verdict: "
  "tunnel down: the tunnel port on blx04 refuses the connection (the user's Mac keeps the tunnel)' and 'evidence: no "
  "listener on 127.0.0.1:22788 (ss -ltn): nothing was opened'. "
  f"Fix (commit c32c43d08cb5 and the one after it, head {head}, on fasth3-opt in /home/smarton/fasth3/tt-metal): every "
  "remote call of automove has a time limit and the whole run 200 s; a call that gets no answer ends the run with exit 0, "
  "and the 3rd such run in a row reports it once; the moves write to automove.out on the login node under their own lock, "
  "so a cut call stops no move half-way and loses no line. "
  "Evidence: tt-project/exabox/test_automove_time.sh passes 6 of 6 and test_submit_time.sh 3 of 3 (CPU-only), stalled runs "
  "end in 60 s and 90 s at the default limits, and the schedule's own runs have ended with rc 0 since 16:29 PST 12-05. "
  f"Run by hand on the live connection at {when}: `submit.sh automove` ended with rc 0 in {secs} s, its move call was "
  f"answered, and the login node has automove.lock (touched {age} s before the look), automove.out ({outsz} bytes), "
  "flock and timeout."),
 "artifacts": [T + "exabox/submit.sh", T + "exabox/test_automove_time.sh", T + "exabox/EXABOX.md", T + "t1374/live-check.sh",
               T + "t1374/NOTES.md", O + ".stderr", O + ".look"],
 "metrics": {"test_automove_time.sh": "6 of 6", "test_submit_time.sh": "3 of 3", "live hand run rc": 0,
             "live hand run seconds": int(secs), "stalled run ends after (default limits)": "60 s (toolkit sync), 90 s (move call)",
             "schedule limit": "240 s", "schedule rc 0 since": "16:29 PST 12-05"},
 "tried": [
  {"title": "a time limit on every remote call of automove and 200 s for the run", "outcome": "kept",
   "result": "a stalled run ends in 60-90 s with exit 0, under the schedule's 240 s"},
  {"title": "moves spooled to automove.out on the login node under automove.lock", "outcome": "kept",
   "result": "a cut call loses no move line; checked by the test and by the live run"},
  {"title": "`ttp schedules FastH3 run exabox-automove` as the proof run", "outcome": "shelved",
   "result": "gave no answer in 120 s; the schedule's own records and the hand run are the proof"}],
 "context_gaps": [
  "The task text said the schedule 'does nothing until fixed'; its records show it kept running every 5 min and ended with rc 0 again from 16:29 PST.",
  "While the tunnel was down the live path could not be run; this check ran it when the connection came back."],
 "followups": [
  {"title": "exabox: time limits on the other remote calls, and a 'stalled' answer from the shared connection",
   "spec": "On 2026-12-05 from about 16:07 PST the tunnel behind FastH3's shared exabox connection was nearly stalled while "
           "`tt-project/harness/bin/fasth3-exabox-conn up` and `status` said up (task 1374). Three things were left as they are: "
           "(1) `tt-project/harness/bin/fasth3-score-exabox`: its small locked calls and its bulk uploads have no time limit; a "
           "stuck toolkit rsync of task 1369 held the `exabox` lock for over 10 min, and bulk uploads starve small calls on a slow "
           "tunnel. Give each locked call a `timeout -k 5 N` sized to its work and let the caller retry. "
           "(2) `tt-project/exabox/submit.sh`: only `automove` has limits (helper `am`); the other commands' `lk` calls can still "
           "hang. Give them limits the same way. "
           "(3) `fasth3-exabox-conn up` and `diagnose` only check the local master. Add a bounded answer check (one `true` over "
           "the connection, at most once a minute, its result kept in tt-project/state/exabox-conn/) so `status` and `diagnose` "
           "can say stalled. CPU-only tests with stand-ins as in tt-project/exabox/test_automove_time.sh; no device job."},
  {"title": "upstream: the fix task for a command schedule says it 'does nothing until fixed' though it keeps running",
   "spec": "FastH3 task 1374: schedule exabox-automove hit its 240 s limit twice (16:11 and 16:22 PST 12-05) and the fix task's "
           "text said it 'failed twice in a row and does nothing until fixed'. `ttp schedules FastH3 show exabox-automove` shows "
           "it kept running every 5 min and ended with rc 0 from 16:29 PST with no change. Make the text say what holds (still "
           "running, or switched off). Also seen once, cause not found: `ttp schedules FastH3 run exabox-automove` printed "
           "nothing for 120 s at about 16:44 PST."}],
}
os.makedirs(os.path.dirname(res) or ".", exist_ok=True)
json.dump(r, open(res + ".tmp", "w"), indent=1); os.replace(res + ".tmp", res)
EOF
