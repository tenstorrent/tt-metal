#!/bin/bash
# chain1185.sh: task 1185's CPU pair with the authors' code, one arm after the other, the sizing first.
# Launch: ttp detach chain1185 --cores 4 --mem-gb 200 --resumable -- tt-project/t1185/chain1185.sh
#   1. LightX2V 4 forwards (refrun1185.sh r3 cpu-lx). At its first forward sizing1185.py judges the spec's stop
#      condition: 12 forwards and two decodes over 12 hours, or available memory under 40 GB, ends the run here
#      (exit 3, SIZING.json says why) and nothing smaller is rendered.
#   2. HyperFlow 8 forwards (refrun1185.sh r1 cpu-hf), same seed and size: the same start noise.
#   3. post1185.py: the clips, the frames, the numbers and the crops into the output folder.
# CPU only: no device job. Every arm and the post step go through fasth3-cpu (refrun1185.sh). A rerun after a reboot
# (--resumable) skips what is done: an arm with DONE, forwards on disk are replayed, a stop verdict stays a stop.
# Exits: 0 pair and reads done, 3 the sizing stopped the run, 4 the memory floor ended an arm, 5 an arm ran past twice
# its projected time, 6 an arm failed twice, 7 the post step failed, 75 an arm found no room to start in 8 hours.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1185
D=/home/smarton/fasth3/data/t1185; R=/home/smarton/fasth3/data/t1124
OUT=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
S=$D/SIZING.json
mkdir -p "$D" "$OUT"
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
say() { echo "chain1185 $(now): $*"; }
last_note=$(date +%s)
note() { say "$1"; ( cd "$ROOT" && ttp note "$1" ) >> "$D/notes.log" 2>&1 || true; last_note=$(date +%s); }
sizing() { /usr/bin/python3 -I "$T/sizing1185.py" "$D/cpu-lx/progress.jsonl" --since "${began:-0}" "$@"; }
starts() { local n; n=$(grep -c "refrun1185 .* starting" "$D/$1.log" 2>/dev/null); echo "${n:-0}"; }
field() { /usr/bin/python3 -I -c 'import json, sys
v = json.load(sys.stdin).get(sys.argv[1])
print("" if v is None else v)' "$1"; }
count() { local n; n=$(grep -c '"stage": "forward"' "$D/$1/progress.jsonl" 2>/dev/null); echo "${n:-0}"; }
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
stop_arm() { kill -TERM "$ARM" 2>/dev/null; wait "$ARM" 2>/dev/null; }
trap '[ -z "${ARM:-}" ] || kill -TERM "$ARM" 2>/dev/null; exit 143' TERM INT

if [ -f "$S" ] && grep -q '"verdict": "stop' "$S"; then
  say "the sizing already stopped this run ($S): nothing is started"; exit 3
fi

judge() {  # the sizing, once, from the LightX2V arm's rows; a stop ends the arm and the chain
  local j v pid f
  [ ! -f "$S" ] || return 0
  j=$(sizing); v=$(echo "$j" | field verdict)
  case $v in
    go)
      echo "$j" > "$S"
      note "task #1185 sizing: forward 1 of LightX2V at 1344x768, 39 frames on CPU took $(echo "$j" | field forward_1_s) s; 12 forwards and two decodes project to $(echo "$j" | field projection_h) h, under 12 h: the pair goes on ($(now))" ;;
    stop*)
      pid=$(cat "$D/cpu-lx/pid" 2>/dev/null)
      sizing --pid "${pid:-0}" > "$S"
      stop_arm
      f=$(field forward_1_s < "$S")
      if [ -n "$f" ]; then f="took $f s; 12 forwards and two decodes project to $(field projection_h < "$S") h"
      else f="was still running after $(field forward_1_s_at_least < "$S") s; 12 forwards and two decodes project to over $(field projection_h_at_least < "$S") h"; fi
      note "task #1185 sizing: $v. Forward 1 of LightX2V at 1344x768, 39 frames on CPU $f, against the 12 h limit. The run is stopped, nothing smaller is rendered ($(now))"
      exit 3 ;;
  esac
}

arm() {  # <r1|r3> <dir> <label> <forwards>: one arm, one retry
  local which=$1 name=$2 label=$3 forwards=$4 try rc cap n0 f1
  for try in 1 2; do
    [ ! -f "$D/$name/DONE" ] || { say "$label: done"; return 0; }
    n0=$(starts "$name"); began=
    WAIT_MEM=1 "$T/refrun1185.sh" "$which" "$name" >> "$D/$name.log" 2>&1 &
    ARM=$!
    say "$label: started (try $try), log $D/$name.log"
    while kill -0 "$ARM" 2>/dev/null; do
      sleep 30
      [ -n "$began" ] || [ "$(starts "$name")" -le "$n0" ] || began=$(date +%s)  # the reference itself started (room found)
      [ "$name" != cpu-lx ] || judge
      if [ -f "$S" ] && [ -n "$began" ]; then  # past twice the arm's projected time: stopped, the wake judges
        f1=$(field forward_1_s < "$S"); cap=$(awk -v f="${f1:-0}" -v n="$forwards" 'BEGIN { print int(2 * (n * f + 2500 + 900)) }')
        if [ "$cap" -gt 6800 ] && [ $(( $(date +%s) - began )) -gt "$cap" ]; then
          stop_arm
          note "task #1185: $label ran past twice its projected time ($cap s) with $(count "$name") of $forwards forwards done: stopped ($(now))"
          exit 5
        fi
      fi
      if [ $(( $(date +%s) - last_note )) -ge 6000 ]; then
        note "task #1185: $label on CPU, $(count "$name") of $forwards forwards done, $(free_gb) GB of host memory available ($(now))"
      fi
    done
    wait "$ARM"; rc=$?
    [ "$name" != cpu-lx ] || judge
    if [ $rc -eq 0 ] && [ -f "$D/$name/DONE" ]; then
      note "task #1185: $label on CPU is done, $(count "$name") forwards ($(now))"
      return 0
    fi
    if [ $rc -eq 75 ]; then
      if grep -q "this run ends itself" "$D/$name.log"; then
        tail -n 3 "$D/$name.log" > "$D/MEMORY-STOP.txt"
        note "task #1185: $label ended itself, the host's available memory fell under 40 GB ($(now))"
        exit 4
      fi
      note "task #1185: $label found no room to start in 8 hours (200 GB available and under two other references) ($(now))"
      exit 75
    fi
    say "$label: try $try ended with exit $rc; last lines:"; tail -n 20 "$D/$name.log"
  done
  note "task #1185: $label failed twice (exit $rc), log $D/$name.log ($(now))"
  exit 6
}

arm r3 cpu-lx "LightX2V 4 forwards" 4
arm r1 cpu-hf "HyperFlow 8 forwards" 8

mkdir -p "$D/post-scratch" && cd "$D/post-scratch" || exit 7
# The emptied environment keeps the device mask as this run has it (devices stay hidden: CPU only).
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1185 "${MASK[@]}" \
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/post1185.py" \
  --out "$OUT" --hf "$D/cpu-hf" --lx "$D/cpu-lx" --picture "$D/inputs/ex4-first.png" --scratch "$D/post-scratch" \
  > "$D/post.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  say "post1185.py ended with exit $rc; last lines:"; tail -n 20 "$D/post.log"
  note "task #1185: both arms are done, the read step failed (exit $rc), log $D/post.log ($(now))"
  exit 7
fi
note "task #1185: the CPU pair is rendered and read: $OUT/rows.txt ($(now))"
exit 0
