#!/bin/bash
# task #2040, job j3 (the count of forwards): once the CPU rescore (detached t2040-cpuvb3) has ended,
# write the three judge-<arm>-cpu.txt files and build the final hand-off as $W/result.json
# (and as $1/result.json when a folder is given). Model-free, no device, safe to run again.
set -u
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs/8287
D=/home/smarton/fasth3/data/t2040
W=$D/handoff-build
RC=$R/t2040-cpuvb3.rc
mkdir -p "$W" && rm -f "$W/result.json"
for f in "$R"/*.py "$R"/*.json "$R"/*.md "$R"/*.txt "$R"/*.keep; do
  [ -f "$f" ] || continue
  [ "$(basename "$f")" = result.json ] && continue
  [ "$(stat -c %s "$f")" -lt 2000000 ] && cp -p "$f" "$W/"
done
vb=cpu
if [ "${T2040_FINISH_TEST:-0}" = 1 ]; then
  vb=device
else
  rc=missing; [ -f "$RC" ] && rc=$(head -c 8 "$RC" | tr -dc '0-9')
  ok=1; [ "$rc" = 0 ] || ok=0
  if [ "$ok" = 1 ]; then
    for a in w73a w63a w82a; do
      out=$D/read/$a/judge-$a-cpu.txt
      ( cd "$ROOT" && python3 tt-project/t2040/judge2040.py "$a" --forwards \
          --vb-left "$D/score/cpu-j3-srv-s%s.log" --vb-right "$D/score/cpu-j3-$a-s%s.log" ) > "$out.new" 2> "$W/judge-$a-cpu.err"
      if grep -q '\[cpu\]' "$out.new"; then mv "$out.new" "$out"; else ok=0; rm -f "$out.new"; fi
    done
  fi
  if [ "$ok" != 1 ]; then
    vb=device
    python3 - "$W/j3.json" "$rc" <<'EOF'
import json, sys
j = json.load(open(sys.argv[1]))
j["cpu_line_pending"] = ("The CPU rescore did not give its rows (exit %s); the device-backend lines stand, and no verdict "
                         "depends on the rescore, since every arm misses other lines." % sys.argv[2])
json.dump(j, open(sys.argv[1], "w"), indent=1)
EOF
    echo "RESCORE FAILED rc=$rc: built with the device-backend lines"
  fi
fi
cd "$W" && T2040_ART_RUN=$R python3 build_result.py done "$vb" "$(cat checks-text.txt)" yes > "$W/build.log" 2>&1 || { echo "BUILD FAILED: $(tail -n 3 "$W/build.log")"; exit 1; }
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); m=r["message"]; assert r["status"]=="done" and "{table_" not in m and "{cpu_line}" not in m; print("status", r["status"], "message", len(m), "cells", sorted(r["cells"]))' "$W/result.json" || { echo "RESULT CHECK FAILED"; exit 1; }
[ -n "${1:-}" ] && cp "$W/result.json" "$1/result.json"
echo "FINISH-J3 OK vb=$vb -> $W/result.json"
