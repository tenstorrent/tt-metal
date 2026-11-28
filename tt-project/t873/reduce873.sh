#!/bin/bash
# t873: fetch the exabox run (rsync resumes), reduce both profiled arms, then print the two-arm table.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
R=${1:?run dir}
tt-project/harness/bin/ttp lock exabox -- tt-project/exabox/submit.sh fetch "$(basename "$R")"
echo "fetch rc=$?"
for a in out_sprofg out_nprofg; do
  tt-project/harness/bin/fasth3-cpu python3 tt-project/t840/reduce840.py "$R/$a"
  echo "reduce $a rc=$?"
done
python3 tt-project/t873/table873.py "$R" --json "$R/table873.json" > "$R/table873.txt"
echo "table rc=$?"
tt-project/harness/bin/ttp progress report result --key reduce873 "t873 exabox table written: $R/table873.txt" || true
