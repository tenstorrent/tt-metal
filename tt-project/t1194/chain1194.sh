#!/bin/bash
# chain1194.sh: task 1194's CPU pair with the authors' code at 1344x768, 39 frames, taken up from task 1185's saved
# state (/home/smarton/fasth3/data/t1185: LightX2V's text state, start noise and forward 1 are on disk; ref1194.py
# reads them back). One arm after the other. Task 1185's chain1185.sh, changed for this run:
#   - the cap is 20 h of wall time from this chain's first start ($D/chain1194.start; a rerun keeps it). The stop
#     condition is judged at the start, after every forward and every 30 s between (sizing1194.py): once the
#     projected end of the whole chain passes 20 h, or a forward saw the host's available memory under 40 GB, the
#     chain ends (exit 3, STOP-1194.json says why) and the task's wake writes up what exists as partial.
#   - the first start needs 230 GB of host memory available (exit 75 with nothing started if not).
#   - every ended forward appends one line to tt-project/t1194/NOTES.md (committed with tp-commit), with a ttp note
#     and a progress record on obligations o413 and o440: no model is needed for them.
#   - the moment LightX2V's clip exists, between1194.sh reads it alone, before HyperFlow starts (fasth3-cpu runs one
#     process of a task at a time, so the read has to sit between the arms); its exit code goes to between1194.done.
#   - the read of the pair is post1194.sh.
# Launch: ttp detach chain1194 --cores 4 --mem-gb 200 --resumable -- tt-project/t1194/chain1194.sh
# CPU only: no device job. Every arm and read goes through fasth3-cpu. A rerun after a reboot (--resumable) skips
# what is done: an arm with DONE, forwards on disk are replayed, a stop stays a stop.
# Exits: 0 pair rendered and read, 3 the stop condition ended the run, 4 the memory floor ended an arm, 6 an arm
# failed twice, 7 the read of the pair failed, 75 no room to start.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1194
D=/home/smarton/fasth3/data/t1185; R=/home/smarton/fasth3/data/t1124
OUT=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
S=$D/SIZING-1194.json; STOP=$D/STOP-1194.json; STARTF=$D/chain1194.start
START_FIRST_GB=230
mkdir -p "$D" "$OUT"
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
say() { echo "chain1194 $(now): $*"; }
last_note=$(date +%s)
note() {  # a ttp note, and the same line as progress on the two orders
  local o
  say "$1"
  ( cd "$ROOT" && ttp note "$1" ) >> "$D/notes.log" 2>&1 || true
  for o in o413 o440; do
    ( cd "$ROOT" && ttp obligation --task 1194 progress "$o" "$1; files $D/cpu-lx/progress.jsonl, $D/cpu-hf/progress.jsonl, $S" ) >> "$D/notes.log" 2>&1 || true
  done
  last_note=$(date +%s)
}
report() { ( cd "$ROOT" && ttp progress report "$@" ) >> "$D/notes.log" 2>&1 || true; }
starts() { local n; n=$(grep -c "refrun1194 .* starting" "$D/$1.log" 2>/dev/null); echo "${n:-0}"; }
field() { /usr/bin/python3 -I -c 'import json, sys
v = json.load(sys.stdin).get(sys.argv[1])
print("" if v is None else v)' "$1"; }
count() { local n; n=$(grep -c '"stage": "forward"' "$D/$1/progress.jsonl" 2>/dev/null); echo "${n:-0}"; }
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
stop_arm() { [ -z "${ARM:-}" ] || { kill -TERM "$ARM" 2>/dev/null; wait "$ARM" 2>/dev/null; }; }
trap '[ -z "${ARM:-}" ] || kill -TERM "$ARM" 2>/dev/null; exit 143' TERM INT

if [ -f "$STOP" ]; then
  say "the stop condition already ended this run ($STOP): nothing is started"; exit 3
fi
if [ ! -s "$STARTF" ]; then
  have=$(free_gb)
  if [ "$have" -lt "$START_FIRST_GB" ]; then
    say "$have GB of host memory available, the first start needs $START_FIRST_GB GB: nothing is started"
    report refusal "$have GB of host memory available, the first start needs $START_FIRST_GB GB"
    exit 75
  fi
  date +%s > "$STARTF.tmp" && mv "$STARTF.tmp" "$STARTF"
  say "first start, $have GB of host memory available; the 20 h cap counts from now"
else
  say "taken up again; the 20 h cap counts from $(TZ=America/Los_Angeles date -d "@$(cat "$STARTF")" '+%m-%d %H:%M PST')"
fi
START_T=$(cat "$STARTF")
RUNNING=none; began=

judge() {  # the stop condition, from what is on disk; a stop ends the running arm and the chain
  local j v
  j=$(/usr/bin/python3 -I "$T/sizing1194.py" "$D" --start "$START_T" --running "$RUNNING" --arm-start "${began:-0}") || return 0
  [ -n "$j" ] || return 0
  echo "$j" > "$S.tmp" && mv "$S.tmp" "$S"
  v=$(echo "$j" | field verdict)
  case $v in
    stop*)
      cp "$S" "$STOP"
      stop_arm
      note "task #1194 CPU chain: $v. Projected end of the whole chain $(field projection_h < "$STOP") h against the 20 h cap, lowest host memory available in a forward $(field memory_available_lowest_gb_in_a_forward < "$STOP") GB (floor 40); LightX2V $(count cpu-lx) of 4 and HyperFlow $(count cpu-hf) of 8 forward rows on disk. The chain is stopped; what exists is written up as partial ($(now))"
      report failure "the stop condition ended the chain: $v"
      exit 3 ;;
  esac
}

forward_line() {  # <dir> <label> <forwards>: one line for the forward that just ended, into NOTES.md, a note
  local name=$1 label=$2 forwards=$3 line eta
  line=$(/usr/bin/python3 -I -c 'import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
fw = [r for r in rows if r.get("stage") == "forward"]
last = fw[-1]
s = json.load(open(sys.argv[2]))
mem = (last.get("memory_gb") or {})
print("%s forward %d of %s ended (%.0f s; this process at most %s GB, lowest host memory available in it %s GB). "
      "Projected end of the whole chain: %s h of the 20 h cap (%s)." % (
          sys.argv[3], last["index"], sys.argv[4], last["seconds"], mem.get("VmHWM"), mem.get("MemAvailable_lowest"),
          s.get("projection_h"), s.get("verdict")))' "$D/$name/progress.jsonl" "$S" "$label" "$forwards" 2>/dev/null) || line="$label: a forward ended, $(count "$name") forward rows on disk"
  echo "- $(now), chain1194 (no model): $line" >> "$T/NOTES.md"
  ( cd "$ROOT" && tt-project/harness/bin/tp-commit "tt-project: t1194 NOTES.md, a line of the CPU chain ($label, $(count "$name") forward rows)

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1194/NOTES.md ) >> "$D/notes.log" 2>&1 || true
  note "task #1194 CPU chain: $line ($(now))"
  eta=$(field projection_s < "$S" 2>/dev/null); eta=$(( START_T + ${eta:-0} ))
  report result "$line" --eta "$eta" --eta-basis "sizing1194.py after this forward: time gone plus the forwards, decodes and loads left"
}

arm() {  # <r1|r3> <dir> <label> <forwards>: one arm, one retry
  local which=$1 name=$2 label=$3 forwards=$4 try rc n0 seen c
  for try in 1 2; do
    [ ! -f "$D/$name/DONE" ] || { say "$label: done"; return 0; }
    n0=$(starts "$name"); began=; RUNNING=none; seen=$(count "$name")
    WAIT_MEM=1 "$T/refrun1194.sh" "$which" "$name" >> "$D/$name.log" 2>&1 &
    ARM=$!
    say "$label: started (try $try), log $D/$name.log"
    while kill -0 "$ARM" 2>/dev/null; do
      sleep 30
      if [ -z "$began" ] && [ "$(starts "$name")" -gt "$n0" ]; then  # the reference itself started (room found)
        began=$(date +%s); RUNNING=$name
      fi
      judge
      c=$(count "$name")
      if [ "$c" -gt "$seen" ]; then seen=$c; forward_line "$name" "$label" "$forwards"; fi
      if [ $(( $(date +%s) - last_note )) -ge 6000 ]; then
        note "task #1194 CPU chain: $label, $(count "$name") forward rows of $forwards on disk, projected end of the whole chain $(field projection_h < "$S") h of the 20 h cap, $(free_gb) GB of host memory available ($(now))"
      fi
    done
    wait "$ARM"; rc=$?; ARM=
    c=$(count "$name")
    if [ "$c" -gt "$seen" ]; then seen=$c; RUNNING=none; judge; forward_line "$name" "$label" "$forwards"; fi
    RUNNING=none; began=
    if [ $rc -eq 0 ] && [ -f "$D/$name/DONE" ]; then
      judge
      note "task #1194 CPU chain: $label is rendered and decoded, clip $D/$name/$which.mp4, frames $D/$name/frames; projected end of the whole chain $(field projection_h < "$S") h of the 20 h cap ($(now))"
      report result "$label rendered and decoded"
      return 0
    fi
    if [ $rc -eq 75 ]; then
      if grep -q "this run ends itself" "$D/$name.log"; then
        tail -n 3 "$D/$name.log" > "$D/MEMORY-STOP.txt"
        note "task #1194 CPU chain: $label ended itself, the host's available memory fell under 40 GB; its forwards on disk are kept. The chain is stopped; what exists is written up as partial ($(now))"
        report failure "$label ended itself at the 40 GB memory floor"
        exit 4
      fi
      note "task #1194 CPU chain: $label found no room to start in 8 hours (200 GB available and under two other references) ($(now))"
      report refusal "$label found no room to start in 8 hours"
      exit 75
    fi
    say "$label: try $try ended with exit $rc; last lines:"; tail -n 20 "$D/$name.log"
    report failure "$label: try $try ended with exit $rc"
    judge
  done
  note "task #1194 CPU chain: $label failed twice (exit $rc), log $D/$name.log ($(now))"
  exit 6
}

judge
arm r3 cpu-lx "LightX2V 4 forwards" 4

if [ ! -f "$D/between1194.done" ]; then  # LightX2V's clip read alone, before HyperFlow starts; a failure stops nothing
  if [ -x "$T/between1194.sh" ]; then
    timeout -k 30 900 "$T/between1194.sh" > "$D/between1194.log" 2>&1; rc=$?
  else
    echo "no $T/between1194.sh" > "$D/between1194.log"; rc=127
  fi
  echo "$rc" > "$D/between1194.done"
  note "task #1194 CPU chain: LightX2V's CPU clip read alone, exit $rc (0 = read): $OUT/lx-alone.txt, log $D/between1194.log; HyperFlow starts now ($(now))"
  [ "$rc" -eq 0 ] && report result "LightX2V's CPU clip read alone" || report failure "the read of LightX2V's clip alone ended with exit $rc"
fi

judge
arm r1 cpu-hf "HyperFlow 8 forwards" 8

timeout -k 30 1800 "$T/post1194.sh" > "$D/post1194.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  say "post1194.sh ended with exit $rc; last lines:"; tail -n 20 "$D/post1194.log"
  note "task #1194 CPU chain: both arms are done, the read of the pair failed (exit $rc), log $D/post1194.log ($(now))"
  report failure "the read of the pair ended with exit $rc"
  exit 7
fi
note "task #1194 CPU chain: the CPU pair is rendered and read: $OUT/rows.txt ($(now))"
report result "the CPU pair is rendered and read"
exit 0
