#!/bin/bash
# Task 2056: every reader of PASSLINE.md except VBench on one model's same-noise pairs (srv = overlap 64, left;
# ov32 = overlap 32, right), seeds 42-44. Resumable: a result that exists is not read again.
#   bash read2056.sh <flash|lx|hf>
# Clips:    /home/smarton/fasth3/data/t2056/out/<model>/clip-<arm>-s<seed>.mp4 (T2056_OUT replaces the folder)
# Results:  /home/smarton/fasth3/data/t2056/read/<model>/{pic,seam,crop,side}-s<seed>.json, bg.jsonl, log/
# Pictures: /home/smarton/fasth3/private/t2056/<model>/{side-s<seed>.mp4, worst-s<seed>.png, seam-s<seed>-<n>.png,
#           crop-s<seed>-f<frame>-<subject|bg>.png, bg/}
# Readers a seed, in this order: pic (pic2056.py), seam (seam2056.py), bg (t990/bgstab.py, Y plane), crop
# (crop2056.py), side (pic2056.py side). Each runs through fasth3-cpu, one at a time, on this host only.
# Ends with "READ2056 <model> done" (exit 0), or names the failing readers (exit 1) or the seeds without a clip
# pair (exit 3). The table: judge2056.py <model>; the seconds: secs2056.py <model>.
set -u
MODEL=${1:?usage: read2056.sh <flash|lx|hf>}
case "$MODEL" in flash | lx | hf) ;; *) echo "read2056.sh: model $MODEL is not flash, lx or hf" >&2; exit 2 ;; esac
ROOT=/home/smarton/fasth3/tt-metal
K=$ROOT/tt-project/t2056
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY=$ROOT/python_env/bin/python
export T2056_OUT=${T2056_OUT:-/home/smarton/fasth3/data/t2056/out/$MODEL}
export T2056_READ=${T2056_READ:-/home/smarton/fasth3/data/t2056/read/$MODEL}
export T2056_PRIV=${T2056_PRIV:-/home/smarton/fasth3/private/t2056/$MODEL}
OUT=$T2056_OUT READ=$T2056_READ PRIV=$T2056_PRIV
mkdir -p "$READ/log" "$PRIV/bg" || exit 2
exec 9> "$READ/lock"
flock -n 9 || { echo "read2056.sh: another read of $MODEL holds $READ/lock" >&2; exit 4; }
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S') PST $*"; }
FAILED="" MISSING="" T0=$SECONDS

have() { # have <reader> <seed>: is this result there
  if [ "$1" = bg ]; then
    [ -s "$READ/bg.jsonl" ] && grep -q "\"label\": \"s$2\"" "$READ/bg.jsonl"
  else
    [ -s "$READ/$1-s$2.json" ]
  fi
}

step() { # step <reader> <seed> <command ...>
  local name=$1 seed=$2 t0=$SECONDS rc
  shift 2
  if have "$name" "$seed"; then
    say "$name s$seed: result there, skipped"
    return 0
  fi
  "$CPU" "$@" > "$READ/log/$name-s$seed.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! have "$name" "$seed"; then
    FAILED="$FAILED $name-s$seed"
    say "$name s$seed: FAILED rc=$rc ($READ/log/$name-s$seed.log): $(tail -n 2 "$READ/log/$name-s$seed.log" | tr '\n' ' ' | cut -c1-300)"
    return 1
  fi
  say "$name s$seed: done in $((SECONDS - t0)) s"
}

for s in 42 43 44; do
  if [ ! -s "$OUT/clip-srv-s$s.mp4" ] || [ ! -s "$OUT/clip-ov32-s$s.mp4" ]; then
    MISSING="$MISSING s$s"
    say "s$s: no clip pair under $OUT, not read"
    continue
  fi
  step pic "$s" "$PY" "$K/pic2056.py" "$MODEL" "$s"
  step seam "$s" "$PY" "$K/seam2056.py" "$MODEL" "$s"
  echo "s$s $OUT/clip-srv-s$s.mp4 $OUT/clip-ov32-s$s.mp4" > "$READ/bg-pair-s$s.txt"
  step bg "$s" "$PY" "$ROOT/tt-project/t990/bgstab.py" --pairs "$READ/bg-pair-s$s.txt" --out "$READ/bg.jsonl" \
    --viz "$PRIV/bg" --yplane
  step crop "$s" "$PY" "$K/crop2056.py" "$MODEL" "$s"
  step side "$s" "$PY" "$K/pic2056.py" "$MODEL" "$s" side
done

if [ -n "$FAILED" ]; then
  say "READ2056 $MODEL FAILED readers:$FAILED (after $((SECONDS - T0)) s)"
  exit 1
fi
if [ -n "$MISSING" ]; then
  say "READ2056 $MODEL not done: no clip pair for$MISSING (the rest is read, $((SECONDS - T0)) s)"
  exit 3
fi
say "READ2056 $MODEL done in $((SECONDS - T0)) s: results $READ, pictures $PRIV"
