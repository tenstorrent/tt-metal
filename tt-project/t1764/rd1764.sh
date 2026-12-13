#!/bin/bash
# rd1764.sh first|all : task 1764, scene 2 (owl, start picture only, 243 and 124 frames): rd1757.sh of task 1757 with my labels, clips and pictures; its tools ($L/t1757/rd) unchanged.
#   first: seed 44 start picture of arms v13 and v12 (and of the cold job's v12 clip): encode, rule block, dark rows, pair.
#   all:   every clip of both arms (a clip already read is skipped), B3 for first+last, pairs with stills, lines, seconds.
# One process an arm and job kind (at most 6 at once, 4 threads each), pairs three at a time; call it under nice 19. Work dir: <lane>/t1757/rdw (enc, measures, rows, pairs,
# stills, rd.log). It prints the tables at the end; a rerun only prints them again.
set -u
L=/mnt/raid/smarton/fasth3-c21u08; T=$L/t1764; R=$L/t1757/rd; PY=$L/venv/bin/python
PIC=$T/frames/ow-first.png; LASTP=$T/frames/ow-last.png
W=$T/rdw; mkdir -p "$W/enc" "$W/measures" "$W/rows" "$W/pairs" "$W/stills" "$W/done"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mode=${1:-first}
A="lows-n243-f4-a-s42"
case $mode in first) CLIPS="$A" ;; *) CLIPS="$A lows-n243-f4-a-s43 lows-n124-f4-a-s42 lows-n124-f4-a-s43" ;; esac
LABELS="t1764v13-served t1764v12-served t1764v12cold-served"
yuv() { ls "$T/out/$1/frames/"*"-$2.yuv" 2>/dev/null | head -1; }

arm() {  # one label and job kind (a start picture, e first+last): encode, rule block (once a clip), dark rows, B3
  local lab=$1 m=$2 c y n
  for c in $CLIPS; do
    case $c in *-$m-s*) ;; *) continue ;; esac
    y=$(yuv "$lab" "$c"); [ -n "$y" ] || { echo "RD no frames: $lab $c"; continue; }
    n=$(basename "$y" .yuv)
    if [ ! -e "$W/done/$n.rule" ]; then
      "$PY" "$R/rule1757.py" --pic "$PIC" --last "$LASTP" "$lab.$m" "$(dirname "$y")" "$W" "$n" >> "$W/rd-$lab.log" 2>&1 \
        && touch "$W/done/$n.rule" || echo "RD rule failed: $n (see $W/rd-$lab.log)"
    fi
    [ -s "$W/enc/$n.mp4" ] || { echo "RD no encode: $n"; continue; }
    if [ ! -s "$W/rows/$n.dark.txt" ]; then
      "$PY" "$R/dark1757.py" "$PIC" "$W/enc/$n.mp4" > "$W/rows/$n.dark.tmp" 2>> "$W/rd-$lab.log" \
        && mv "$W/rows/$n.dark.tmp" "$W/rows/$n.dark.txt" || echo "RD dark failed: $n"
    fi
    case $c in *-e-s*)
      [ -s "$W/rows/$n.b3.txt" ] || "$PY" "$R/b31757.py" "$LASTP" "$W/enc/$n.mp4" > "$W/rows/$n.b3.txt" 2>> "$W/rd-$lab.log" \
        || echo "RD b3 failed: $n" ;;
    esac
  done
}

for lab in $LABELS; do for m in a e; do arm "$lab" $m & done; done
wait

for c in $CLIPS; do  # pairs: v1.3 left, v1.2 right (the cold job's v1.2 clip only where the two-arm job left none)
  a=$(yuv t1764v13-served "$c"); b=$(yuv t1764v12-served "$c"); rl="v1.2 (Console's)"
  [ -z "$b" ] && { b=$(yuv t1764v12cold-served "$c"); rl="v1.2 (Console's), cold job"; }
  [ -n "$a" ] && [ -n "$b" ] || { echo "RD no pair: $c"; continue; }
  [ -s "$W/pairs/pair-$c.mp4" ] && continue
  { "$PY" "$R/pair1757.py" "$W/pairs/pair-$c.tmp.mp4" "$a" "v1.3 (ours)" "$b" "$rl" --stills "$W/stills/$c" >> "$W/rd-pair-$c.log" 2>&1 \
    && mv "$W/pairs/pair-$c.tmp.mp4" "$W/pairs/pair-$c.mp4" || echo "RD pair failed: $c"; } &
  np=$((${np:-0} + 1)); [ $((np % 3)) -eq 0 ] && wait
done
wait

echo "== bright end and means (dark1757.py rows read by b1any.py)"
"$PY" "$R/b1any.py" "$W"/rows/*.dark.txt 2>&1
echo "== dark1757.py mean rows"
grep -h "tags range\|mean Y" "$W"/rows/*.dark.txt | cut -c1-260
echo "== lines A, B1, B2 (lines2dp.py)"
for f in "$W"/measures/*.rule.txt; do [ -s "$f" ] && { echo "-- $(basename "$f")"; "$PY" "$R/lines2dp.py" "$f" 2>&1; }; done
echo "== B3 (first+last: last frame against the last picture)"
cat "$W"/rows/*.b3.txt 2>/dev/null | cut -c1-260
echo "== seconds (results.jsonl; warm clips are rows with warm_up_clip false and first_clip_of_process false)"
for lab in $LABELS; do
  "$PY" - "$lab" "$T/out/$lab/results.jsonl" <<'EOF'
import json, sys
lab, path = sys.argv[1], sys.argv[2]
try:
    recs = [json.loads(x) for x in open(path) if x.strip()]
except OSError as e:
    print("--", lab, "no results.jsonl:", e); sys.exit(0)
print("--", lab, len(recs), "records; keys of the last:", " ".join(sorted(recs[-1].keys()))[:700] if recs else "")
for r in recs:
    if "call_s" not in r:
        continue
    st = r.get("step_t") or []
    fw = [round(b - a, 3) for a, b in zip(st, st[1:])] if st and not isinstance(st[0], (list, dict)) else st
    row = {k: r.get(k) for k in ("name", "clip", "warm_up_clip", "first_clip_of_process", "call_s", "export_s", "host_state", "load1")}
    print(json.dumps(row)[:330], "| steps", json.dumps(fw)[:160], "| decode", json.dumps(r.get("decode_profile"))[:260])
EOF
done
echo "== errors"; cat "$W"/measures/*.err 2>/dev/null | tail -8 | cut -c1-240; ls "$W/pairs" "$W/stills" 2>/dev/null | tr '\n' ' ' | cut -c1-600; echo; echo RD-END "$mode"
