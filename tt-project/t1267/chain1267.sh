#!/bin/bash
# chain1267.sh: task 1267's CPU references of the first+last-frame LightX2V job with the authors' code, one step
# after the other (fasth3-cpu runs one process of a task at a time):
#   1 noise1344: the 1344x768 x 39 run up to its first forward only: text state and start noise on disk, so the
#     device twin of both sizes can run early (the full run later must draw the same noise, ref1267.py checks it).
#   2 cpu448:  448x256 x 124 frames, 4 forwards (the earlier start-picture reference of this size took 106 min).
#   3 read A:  post1267.sh A, if it exists and the 448x256 twin is on disk (a failure stops nothing).
#   4 cpu1344: 1344x768 x 39 frames, 4 forwards (about 5 h; cap 8 h of wall time from its first start: past it the
#     arm is stopped with its forwards kept on disk, exit 3).
#   5 read B and the table: post1267.sh all, if it exists (a failure stops nothing; the task's wake reads again).
# Every ended forward and step: a ttp note and a progress record on obligation o413 (no model run).
# Launch: ttp detach chain1267 --cores 4 --mem-gb 200 --resumable -- tt-project/t1267/chain1267.sh
# CPU only, no device job. A rerun (--resumable, after a reboot) skips what is done; forwards on disk are replayed.
# Exits: 0 both references rendered, 3 the 8 h cap ended cpu1344, 4 the memory floor ended a run, 6 a run failed
# twice, 75 no room to start.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1267
D=/home/smarton/fasth3/data/t1267; OUT=/home/smarton/fasth3/private/lx-fl-cpu
CAP_S=$((8 * 3600))
mkdir -p "$D" "$OUT"
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
say() { echo "chain1267 $(now): $*"; }
last_note=$(date +%s)
note() {  # a ttp note, and the same line as progress on the order
  say "$1"
  ( cd "$ROOT" && ttp note "$1" ) >> "$D/notes.log" 2>&1 || true
  ( cd "$ROOT" && ttp obligation --task 1267 progress o413 "$1; files $D/cpu448/progress.jsonl, $D/cpu1344/progress.jsonl" ) >> "$D/notes.log" 2>&1 || true
  last_note=$(date +%s)
}
report() { ( cd "$ROOT" && ttp progress report "$@" ) >> "$D/notes.log" 2>&1 || true; }
count() { local n; n=$(grep -c '"stage": "forward"' "$D/$1/progress.jsonl" 2>/dev/null); echo "${n:-0}"; }
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
trap '[ -z "${ARM:-}" ] || kill -TERM "$ARM" 2>/dev/null; exit 143' TERM INT

forward_line() {  # <dir> <label>: one line for the forward that just ended
  local line
  line=$(/usr/bin/python3 -I -c 'import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
last = [r for r in rows if r.get("stage") == "forward"][-1]
mem = last.get("memory_gb") or {}
print("%s forward %d of 4 ended (%.0f s on CPU; this process at most %s GB)" % (
    sys.argv[2], last["index"], last["seconds"], mem.get("VmHWM")))' "$D/$1/progress.jsonl" "$2" 2>/dev/null) || line="$2: a forward ended, $(count "$1") forward rows on disk"
  note "task #1267 CPU chain: $line ($(now))"
  report result "$line"
}

arm() {  # <dir> <width> <height> <frames> <lift|-> <label> [cap]: one full reference, one retry
  local name=$1 w=$2 h=$3 f=$4 lift=$5 label=$6 cap=${7:-} try rc seen c t0
  [ "$lift" = lift ] || lift=
  for try in 1 2; do
    [ ! -f "$D/$name/DONE" ] || { say "$label: done"; return 0; }
    if [ -n "$cap" ] && [ ! -s "$D/$name.start" ]; then date +%s > "$D/$name.start"; fi
    seen=$(count "$name")
    WAIT_MEM=1 "$T/refrun1267.sh" "$name" "$w" "$h" "$f" $lift >> "$D/$name.log" 2>&1 &
    ARM=$!
    say "$label: started (try $try), log $D/$name.log"
    while kill -0 "$ARM" 2>/dev/null; do
      sleep 30
      c=$(count "$name")
      if [ "$c" -gt "$seen" ]; then seen=$c; forward_line "$name" "$label"; fi
      if [ -n "$cap" ]; then
        t0=$(cat "$D/$name.start")
        if [ $(( $(date +%s) - t0 )) -gt "$CAP_S" ]; then
          kill -TERM "$ARM" 2>/dev/null; wait "$ARM" 2>/dev/null; ARM=
          note "task #1267 CPU chain: $label passed its 8 h cap with $(count "$name") of 4 forwards on disk (kept); the chain is stopped ($(now))"
          report failure "$label passed its 8 h cap"
          exit 3
        fi
      fi
      if [ $(( $(date +%s) - last_note )) -ge 6000 ]; then
        note "task #1267 CPU chain: $label, $(count "$name") forward rows of 4 on disk, $(free_gb) GB of host memory available ($(now))"
      fi
    done
    wait "$ARM"; rc=$?; ARM=
    c=$(count "$name")
    if [ "$c" -gt "$seen" ]; then seen=$c; forward_line "$name" "$label"; fi
    if [ $rc -eq 0 ] && [ -f "$D/$name/DONE" ]; then
      note "task #1267 CPU chain: $label is rendered and decoded, clip $D/$name/r3.mp4, frames $D/$name/frames ($(now))"
      report result "$label rendered and decoded"
      return 0
    fi
    if [ $rc -eq 75 ]; then
      if grep -q "this run ends itself" "$D/$name.log"; then
        note "task #1267 CPU chain: $label ended itself, the host's available memory fell under 40 GB; its forwards on disk are kept. The chain is stopped ($(now))"
        report failure "$label ended itself at the 40 GB memory floor"
        exit 4
      fi
      note "task #1267 CPU chain: $label found no room to start in 8 hours (150 GB available and under two other references) ($(now))"
      report refusal "$label found no room to start in 8 hours"
      exit 75
    fi
    say "$label: try $try ended with exit $rc; last lines:"; tail -n 20 "$D/$name.log"
    report failure "$label: try $try ended with exit $rc"
  done
  note "task #1267 CPU chain: $label failed twice (exit $rc), log $D/$name.log ($(now))"
  exit 6
}

read_step() {  # <A|all> <seconds>: the read, if its script is there; a failure stops nothing
  local which=$1 rc
  [ ! -f "$D/post-$which.done" ] || return 0
  if [ -x "$T/post1267.sh" ]; then
    timeout -k 30 "$2" "$T/post1267.sh" "$which" > "$D/post-$which.log" 2>&1; rc=$?
  else
    echo "no $T/post1267.sh" > "$D/post-$which.log"; rc=127
  fi
  [ $rc -ne 0 ] || echo "$rc" > "$D/post-$which.done"
  note "task #1267 CPU chain: read $which ended with exit $rc (0 = read), log $D/post-$which.log, output $OUT ($(now))"
}

say "start, $(free_gb) GB of host memory available"
# 1 the start noise of the serving-size run, early
if [ ! -f "$D/cpu1344/noise-audio.pt" ]; then
  NOISE_ONLY=1 WAIT_MEM=1 "$T/refrun1267.sh" cpu1344 1344 768 39 lift >> "$D/noise1344.log" 2>&1 &
  ARM=$!; wait "$ARM"; rc=$?; ARM=
  if [ $rc -eq 0 ] && [ -f "$D/cpu1344/noise-audio.pt" ]; then
    note "task #1267 CPU chain: the authors' code takes the first+last-frame job at 1344x768 x 39 frames up to its first forward; text state and start noise saved in $D/cpu1344 ($(now))"
  else
    say "noise1344 ended with exit $rc; last lines:"; tail -n 20 "$D/noise1344.log"
    note "task #1267 CPU chain: the 1344x768 noise-only run ended with exit $rc and left no start noise, log $D/noise1344.log; the 448x256 run goes on ($(now))"
    report failure "the 1344x768 noise-only run ended with exit $rc"
  fi
fi
arm cpu448 448 256 124 - "448x256 x 124 frames"
read_step A 1200
arm cpu1344 1344 768 39 lift "1344x768 x 39 frames" cap
read_step all 2400
note "task #1267 CPU chain: both CPU references are rendered ($(now))"
report result "both CPU references are rendered"
exit 0
