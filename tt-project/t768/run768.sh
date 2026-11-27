#!/bin/bash
# t768: run order768.py over task 764's Q/K dumps, one at a time through fasth3-cpu. Dumps already in rows.jsonl
# are skipped, so a rerun resumes. Usage: run768.sh <clip>:<step>:<layer> ...   (clip is f243 or f158)
set -u
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/t768/rows.jsonl
for spec in "$@"; do
  IFS=: read -r clip step layer <<<"$spec"
  dir=/home/smarton/fasth3/data/t764/masks/$clip
  name=qk_sol_tau1.0_step${step}_layer${layer}
  if grep -q "\"dump\": \"$name\", \"clip\": \"$clip\"" "$OUT" 2>/dev/null; then
    echo "[run768] skip $clip $name"
    continue
  fi
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" "$ROOT/tt-project/t768/order768.py" \
    "$dir/$name.pt" --sem-from "$dir/qk_sol_tau1.0_step${step}_layer0.pt" --out "$OUT" | grep -v '^\[t768\] head'
done
echo "[run768] all done"
