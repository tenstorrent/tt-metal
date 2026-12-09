#!/bin/bash
# t1599, blx04 side: the wait for sulphur's word that f302 is free, and the step that opens the lane then.
# Sulphur keeps f302 for its rollout (its task 9942), its stream proof (9941) and its Flash proof (9870) and asked for no
# FastH3 job before its note that f302 is free (its notes 89873ce2fd76d25b and d5b42ce215252d3b). Until then the lane is
# shut on the box by its HOLD file and has no READY (READY.held is the finished text of 03:51 EST 12-09).
#   open1599.sh probe      a retry_when: 0 once a note of sulphur newer than the last one read names f302 with a word of
#                          release, or the late time is over (a run then reads the notes and judges); else one line, 1
#   open1599.sh rewait <id of the newest note read> <minutes, 30..480>
#                          not free yet: progress on o634 and o639, a new late time, the waiting hand-off
#   open1599.sh ask        once, at or after 10:30 EST 12-09 (the time sulphur's note 1c4ee809ab2e3bf6 expected), when no
#                          free note has come: one reply to that note asking whether f302 is free; never twice
#   open1599.sh open <id of sulphur's free note>
#                          READY onto the box, HOLD and READY.held aside, the gate read once, the READY note, the receipts
#                          and the done hand-off. Safe to run twice.
# Only a run that has read sulphur's note as saying f302 is free calls open: no text match decides it. No job is sent here.
# open also wants task 1598's stop path proven (note line `STOPPATH: ok <commit>` of task 1639) and stages our job body and
# the driver of that commit before READY (exit 4: no line yet; 5: job1598.sh changed after BASE, port it first; 3: staging).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=om-f3-gbh02; D=/home/smarton/fasth3/data/t1599
TTP=$P/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
T=$(head -n 1 $P/t1599/LANE)
case $T in /mnt/sulphur/fasth3) ;; *) echo "open1599: LANE is not the lane folder"; exit 2 ;; esac
now() { TZ=America/Toronto date '+%H:%M EST %m-%d'; }
out() { echo "${TTP_RESULT:-${TTP_RUN_DIR:?no TTP_RESULT and no TTP_RUN_DIR}/result.json}"; }
states() {  # sulphur's three tasks, as its own records read now
  local i s o=""
  for i in 9942 9941 9870; do
    s=$(timeout 30 $TTP task sulphur show $i --json 2> /dev/null | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin); print((d.get("task") or d).get("status") or "unread")
except Exception:
    print("unread")')
    o="$o${o:+, }$i ${s:-unread}"
  done
  echo "$o"
}
G=/home/smarton/fasth3/tt-metal
BASE=0d5b8ccc61fb   # task 1598's commit whose stop loop job1599.sh carries (checked by stoptest1599.sh on a stub driver)
stoppath() {  # the commit of the note line `STOPPATH: ok <commit>` of task 1639 (the continuation of 1598), or nothing
  local i c
  for i in 1639 1598; do
    c=$(timeout 15 $TTP task FastH3 show $i 2> /dev/null | grep -aoE 'STOPPATH: ok [0-9a-f]{7,40}' | tail -n 1 | cut -d' ' -f3)
    [ -n "$c" ] && { echo "$c"; return 0; }
  done
  # the progress notes of the runs of the last two days (update of 06:33 EST 12-09); no note of task 1599 writes such a line
  c=$(find $P/state/runs -mindepth 2 -maxdepth 2 -name progress.md -mmin -2880 2> /dev/null | sort -t/ -k1,1 -V \
      | xargs -r grep -ahoE 'STOPPATH: ok [0-9a-f]{7,40}' 2> /dev/null | tail -n 1 | cut -d' ' -f3)
  [ -n "$c" ] && { echo "$c"; return 0; }
  grep -aoE 'STOPPATH: ok [0-9a-f]{7,40}' $P/t1598/NOTES.md 2> /dev/null | tail -n 1 | cut -d' ' -f3
}
case ${1:?probe, rewait, ask or open} in
probe)
  SEEN=17200; LATE=1796820300  # message 17200: sulphur's note d5b42ce215252d3b; 07:45 EST 12-09
  [ -s $D/open.state ] && read -r SEEN LATE < $D/open.state
  case "$SEEN$LATE" in ''|*[!0-9]*) echo "f302 lane: open.state does not read"; exit 2 ;; esac
  if [ "$(date +%s)" -ge "$LATE" ]; then echo "f302 lane: the late time is over: read sulphur's notes and its tasks"; exit 0; fi
  n=$(timeout 40 $TTP said --notes --days 1 -n 30 --json f302 2> /dev/null | python3 -I -c 'import json, re, sys
try:
    d = json.load(sys.stdin)
    items = d if isinstance(d, list) else d.get("items", d.get("results", []))
    pat = re.compile(r"\bfree[sd]?\b|go ahead|\bopen\b|\bclear\b|released|\bresume|may (submit|send|use)", re.I)
    box = re.compile(r"f302|both boxes|all boxes|f3 boxes|tyo2 boxes", re.I)
    # "f302 is not free yet" and "expected free about 10:30" are no release (message 17572 woke a run for nothing)
    neg = re.compile(r"\b(?:not|never|no)\b[^.!?;]{0,30}\bfree|n.t\b[^.!?;]{0,30}\bfree|not yet|expect\w*\s+(?:\w+\s+){0,3}free|\bfree\b[^.!?;]{0,12}\b(?:about|around|by)\s+\d", re.I)
    hit = lambda t: any(pat.search(s) and box.search(s) and not neg.search(s) for s in re.split(r"(?<=[.!?])\s+", t))  # one sentence has both
    print(sum(1 for it in items if it.get("sender") == "sulphur" and str(it.get("id", "")).isdigit()
              and int(it["id"]) > int(sys.argv[1]) and hit(it.get("text") or "")))
except Exception:
    print(0)' "$SEEN" 2> /dev/null)
  # both must be there before a run is worth its money: sulphur's word, and the proven stop path (after job 526 on f202)
  NY="f302 lane: waiting for sulphur's note that f302 is free"
  case ${n:-0} in 0|*[!0-9]*) echo "$(now): no newer note with a word of release" > $D/probe.last; echo "$NY"; exit 1 ;; esac
  C=$(stoppath)
  echo "$(now): $n newer note(s) with a word of release, STOPPATH commit ${C:-none}" > $D/probe.last
  [ -n "$C" ] || { echo "$NY"; exit 1; }
  echo "f302 lane: a newer note of sulphur names f302 with a word of release and the STOPPATH line is there ($C): read the note"
  ;;
rewait)
  S=${2:?the id of the newest note read}; M=${3:?minutes}
  case "$S$M" in *[!0-9]*) echo "rewait: a message id and minutes"; exit 2 ;; esac
  [ "$M" -ge 30 ] && [ "$M" -le 480 ] || { echo "rewait: 30..480 minutes"; exit 2; }
  R=$(out) || exit 2
  LATE=$(( $(date +%s) + M * 60 ))
  echo "$S $LATE" > $D/open.state.new && mv $D/open.state.new $D/open.state
  ST=$(states)
  EV="f302 lane (task 1599): set up and proven (proof clip bytes equal to blx04 job 366), its job body carries task 1598's proven stop path (stub test 7 of 7, 08:41 EST 12-09), kept shut by its HOLD file until sulphur's note that f302 is free (its note 76608329c7779f2a of 10:42 EST 12-09: not free yet, new expected time 16:30 EST 12-09, a note of its own then); sulphur's tasks at $(now): $ST"
  $TTP obligation progress o634 "$EV" | tail -n 1 | cut -c1-160
  $TTP obligation progress o639 "$EV; no Flash job has gone to f302 since the proof clip" | tail -n 1 | cut -c1-160
  python3 -I $P/t1599/result1599.py waiting "$R" "$ST" "$LATE" "$S"
  ;;
ask)
  AT=1796830200; FP=1c4ee809ab2e3bf6  # 10:30 EST 12-09, the time that note of sulphur expected f302 free
  [ -e $D/asked ] && { echo "ask: already asked ($(cat $D/asked)): never twice"; exit 0; }
  [ "$(date +%s)" -ge $AT ] || { echo "ask: not before 10:30 EST 12-09"; exit 1; }
  $TTP note --reply $FP "Is f302 free for FastH3 device jobs now? Your note $FP expected about 10:30 EST 12-09. Until a note of yours says it is free we send nothing to f302 and our lane there stays shut. After it, each job is preemptable, at most 600 s, one at a time, and goes out only when your idle check and the worker's ready-and-idle read pass. A one-line answer is enough: free, or a new expected time. [Authored by AI]" > $D/ask.out 2>&1
  RC=$?; tail -n 3 $D/ask.out | cut -c1-200
  [ $RC = 0 ] || { echo "ask: the note was not taken (rc $RC)"; exit 3; }
  echo "$(now) reply to $FP" > $D/asked
  ;;
open)
  NOTE=${2:?the id of the note that says f302 is free}
  case $NOTE in *[!A-Za-z0-9]*) echo "open: a note id"; exit 2 ;; esac
  R=$(out) || exit 2
  # The three conditions of the coordinator's update of 12-09 (after job 526 on f202): (a) task 1598's stop path is proven
  # (its note line) and our job body and driver are that fixed one, staged here; (b) sulphur's free note, read by the run
  # that calls this; (c) the worker ready and idle right before each submit: submit1599.sh reads ROUTE's hold= and ready=.
  C=$(stoppath); [ -n "$C" ] || { echo "open: no STOPPATH line of task 1639 or 1598 yet: the lane stays shut (open1599.sh rewait)"; exit 4; }
  git -C $G cat-file -e "$C^{commit}" 2> /dev/null || { echo "open: commit $C of the STOPPATH line is not in this checkout"; exit 4; }
  git -C $G diff --quiet $BASE $C -- tt-project/t1598/job1598.sh || { echo "open: job1598.sh changed between $BASE and $C: port that change into job1599.sh's stop loop, run stoptest1599.sh, set BASE, then open again"; exit 5; }
  if [ "$(cut -d' ' -f1 $P/t1599/STOPPATH 2> /dev/null)" != "$C" ]; then
    echo "$C task 1598's stop path, proven (note line STOPPATH: ok $C); job1599.sh carries its stop loop, the driver is its drive_flash1598.py" > $P/t1599/STOPPATH.new && mv $P/t1599/STOPPATH.new $P/t1599/STOPPATH
    (cd $G && $P/harness/bin/tp-commit "tt-project: t1599 STOPPATH $C (the proven stop path our job body and driver carry)" tt-project/t1599/STOPPATH) 2>&1 | tail -n 1 | cut -c1-160
  fi
  $TTP lock $BOX -- $P/t1599/stage1599.sh body | tail -n 1 | grep '^BODY_OK ' || { echo "open: the fixed job body and driver were not staged on the box"; exit 3; }
  $P/t1599/send1599.sh ready | tail -n 1 | grep '^READY_OK ' || { echo "open: READY was not written"; exit 3; }
  SHA=$($TTP lock $BOX -- $SSH $BOX "cd $T && [ \"\$(cat LANE)\" = $T ] && { [ ! -e HOLD ] || mv -f HOLD HOLD.last; } && { [ ! -e READY.held ] || mv -f READY.held READY.held.last; } && [ ! -e HOLD ] && sha256sum READY | cut -c1-16") || { echo "open: the HOLD file was not moved aside"; exit 4; }
  SHA=$(printf '%s\n' "$SHA" | tail -n 1)
  LINE=$($P/t1599/send1599.sh check 2>&1 | tail -n 1 | cut -c1-200)
  LINE="$LINE; the job body and driver on the box carry task 1598's proven stop path $C (stop file, no SIGKILL); this body and driver have not run a job on f302 yet (the same driver ran f202's proof clip, job 544, bytes equal)"
  ST=$(states)
  if [ ! -e $D/opened ]; then
    $TTP note "READY: f302 $T/READY bytes equal: yes; opened $(now) after sulphur's note $NOTE; the gate reads now: $LINE" | tail -n 1 | cut -c1-160
    EV="f302 (om-f3-gbh02) is a FastH3 device lane: $T/READY (sha256 $SHA) issued $(now) after sulphur's note $NOTE; proof clip (Flash 10 s first + last, seed 44) bytes equal to blx04 job 366, 15.23 s against 17.186 s; line in harness/bin/fasth3-lanes.txt; one job: tt-project/t1599/send1599.sh submit"
    $TTP obligation receipt o634 "$EV" | tail -n 1 | cut -c1-160
    $TTP obligation receipt o639 "$EV; the lane's job script runs Flash clips" | tail -n 1 | cut -c1-160
    echo "$(now) $NOTE $SHA" > $D/opened
  fi
  python3 -I $P/t1599/result1599.py done "$R" "$ST" "$NOTE" "$LINE" "$SHA"
  ;;
*) echo "probe, rewait, ask or open"; exit 2 ;;
esac
