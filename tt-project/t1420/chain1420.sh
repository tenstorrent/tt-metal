#!/bin/bash
# chain1420.sh: task 1420's CPU references of HyperFlow with the authors' code, one seed after the other.
# Launch: ttp detach chain1420 --cores 8 --mem-gb 220 --resumable --results 'tt-project/state/runs/<run>/units/*' \
#   --idle-ok "<why>" -- tt-project/t1420/chain1420.sh
# Per seed (SEEDS, default "44 42 43"):
#   1. the start noise with the ltx-rt tree's own call (noise1420.py), unless it is on disk;
#   2. the render (refrun1420.sh <seed>): 107 frames, 1344x768, 8 forwards, into $D/ref-s<seed>;
#   3. post1420.sh <seed>, if it exists: the encode, the difference video, the crops and the measures.
# Notes for people (ttp note) and the record of order o569: at each start, after the first forward with the projected
# end, about every 100 minutes, and at each end. CPU only: no device job. A rerun (--resumable) skips a seed with DONE
# and replays the forwards on disk.
# Exits: 0 all seeds done, 4 the memory floor ended a render, 6 a render failed twice, 75 no room to start in 8 hours.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1420; TTP=$ROOT/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1420; R=/home/smarton/fasth3/data/t1124
TREE=$D/tree-74d30a3909cd; COMMIT=74d30a3909cd
SEEDS=${SEEDS:-"44 42 43"}
mkdir -p "$D/home"
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
at() { TZ=America/Los_Angeles date -d "@$1" '+%m-%d %H:%M PST'; }
say() { echo "chain1420 $(now): $*"; }
last_note=$(date +%s)
note() {
  say "$1"
  ( cd "$ROOT" && "$TTP" note "$1" ) >> "$D/notes.log" 2>&1 || true
  ( cd "$ROOT" && "$TTP" obligation --task 1420 progress o569 "$1" ) >> "$D/notes.log" 2>&1 || true
  last_note=$(date +%s)
}
count() { local n; n=$(grep -c '"stage": "forward"' "$D/ref-s$1/progress.jsonl" 2>/dev/null); echo "${n:-0}"; }
UNITS=${TTP_RUN_DIR:-$D}/units; mkdir -p "$UNITS"
units() {  # one file per forward on disk: `ttp detach --results` counts each as a result of this job
  local n i; n=$(count "$1")
  for i in $(seq 1 "$n"); do [ -e "$UNITS/s$1-forward$i" ] || echo "seed $1 forward $i on disk $(now)" > "$UNITS/s$1-forward$i"; done
}
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
first_forward() {  # seconds of the first forward computed (not replayed) since <unix>, or nothing
  /usr/bin/python3 -I -c 'import json, sys
for line in open(sys.argv[1]):
    row = json.loads(line)
    if row.get("stage") == "forward" and row["unix"] >= float(sys.argv[2]) and row["seconds"] > 120:
        print(int(row["seconds"]), row["index"]); break' "$D/ref-s$1/progress.jsonl" "$2" 2>/dev/null
}
trap '[ -z "${ARM:-}" ] || kill -TERM "$ARM" 2>/dev/null; exit 143' TERM INT
# The emptied environment keeps the device mask as this run has it (devices stay hidden: CPU only).
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")

render() {  # <seed>: one render, one retry
  local seed=$1 name=ref-s$1 try rc began told f1 idx left end
  for try in 1 2; do
    [ ! -f "$D/$name/DONE" ] || { say "seed $seed: done"; return 0; }
    began=$(date +%s); told=
    WAIT_MEM=1 "$T/refrun1420.sh" "$seed" >> "$D/$name.log" 2>&1 &
    ARM=$!
    note "task #1420: CPU reference of HyperFlow with the authors' code started (try $try): hedgehog ex4, seed $seed, 107 frames (4 s), 1344x768, 8 forwards, fp32 on blx04's CPU, ${REF_THREADS:-12} threads on CPUs ${REF_CPUS:-48-63}; $(count "$seed") forwards on disk; log $D/$name.log ($(now))"
    while kill -0 "$ARM" 2>/dev/null; do
      sleep 30
      units "$seed"
      if [ -z "$told" ]; then
        set -- $(first_forward "$seed" "$began")
        if [ $# -eq 2 ]; then
          f1=$1; idx=$2; told=1
          left=$(( (8 - idx) * f1 + 3 * 3600 ))  # the forwards left, then about 3 h for the two decodes and the export
          end=$(( $(date +%s) + left ))
          note "ROWS ref-s$seed projected: forward $idx of 8 of the seed-$seed CPU reference (107 frames, 1344x768, authors' code, fp32, ${REF_THREADS:-12} threads on shared CPUs ${REF_CPUS:-48-63}) took $f1 s; the $((8 - idx)) forwards left and about 3 h of decode project the clip to $(at $end). $(free_gb) GB of host memory available. No frame exists yet: no number ($(now))"
        fi
      fi
      if [ $(( $(date +%s) - last_note )) -ge 6000 ]; then
        note "task #1420: seed-$seed CPU reference, $(count "$seed") of 8 forwards on disk, $(free_gb) GB of host memory available ($(now))"
      fi
    done
    wait "$ARM"; rc=$?; ARM=
    units "$seed"; [ ! -f "$D/$name/DONE" ] || echo "seed $seed rendered $(now)" > "$UNITS/s$seed-clip"
    if [ $rc -eq 0 ] && [ -f "$D/$name/DONE" ]; then
      note "task #1420: seed-$seed CPU reference is rendered ($(count "$seed") forwards): $D/$name/frames, $D/$name/r1.mp4; its rows follow once the difference video and crops are read ($(now))"
      return 0
    fi
    if [ $rc -eq 75 ]; then
      if grep -q "this run ends itself" "$D/$name.log"; then
        tail -n 3 "$D/$name.log" > "$D/MEMORY-STOP.txt"
        note "task #1420: the seed-$seed CPU reference ended itself, the host's available memory fell under its floor; $(count "$seed") forwards are on disk ($(now))"
        exit 4
      fi
      note "task #1420: the seed-$seed CPU reference found no room to start in 8 hours (220 GB available and under two other references) ($(now))"
      exit 75
    fi
    say "seed $seed: try $try ended with exit $rc; last lines:"; tail -n 20 "$D/$name.log"
  done
  note "task #1420: the seed-$seed CPU reference failed twice (exit $rc), log $D/$name.log ($(now))"
  exit 6
}

for seed in $SEEDS; do
  if [ ! -f "$D/noise-s$seed/noise.json" ]; then
    env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1420 "${MASK[@]}" \
      "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/noise1420.py" --tree "$TREE" \
      --commit "$COMMIT" --seed "$seed" --num-frames 107 --out "$D/noise-s$seed" > "$D/noise-s$seed.log" 2>&1 \
      || { note "task #1420: the start noise of seed $seed could not be made, log $D/noise-s$seed.log ($(now))"; exit 6; }
  fi
  render "$seed"
  if [ -x "$T/post1420.sh" ] && [ ! -f "$D/post-s$seed/DONE" ]; then
    "$T/post1420.sh" "$seed" > "$D/post-s$seed.log" 2>&1 \
      || note "task #1420: the read step of seed $seed failed, log $D/post-s$seed.log ($(now))"
  fi
done
exit 0
