#!/bin/bash
# t1065 step 4, the CPU stages in order for the labels named (each stage skips what exists, so a rerun resumes):
# lossless export, the measures, the background rows, the pairs, the sheets, the page. One process at a time, through
# fasth3-cpu (4 threads, nice 19, cores 16-23). A label is named only once its windows are in windows.json (RULE.txt:
# the window is placed before any measure).
#   step4.sh "<s10|s4> ..."      launched with: ttp detach <name> -- tt-project/t1065/step4.sh "s10 s4"
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DEST=${T1065_DEST:-/home/smarton/fasth3/private/streaming/dense-steps}
export T1065_LABELS=${1:?labels}
cd $P || exit 3
run() {
  local st=$1 rc; shift
  echo "== $st $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  harness/bin/fasth3-cpu "$@"; rc=$?
  if [ $rc != 0 ]; then
    echo "STEP4_FAIL $st rc=$rc"
    ttp progress report failure --key t1065-step4 "t1065 step 4 ($T1065_LABELS): stage $st failed, exit $rc" > /dev/null 2>&1 || true
    exit 5
  fi
  ttp progress report result --key t1065-step4-$st "t1065 step 4 ($T1065_LABELS): stage $st ended" > /dev/null 2>&1 || true
}
run export $PY -I t1065/measure1065.py export
run measure $PY -I t1065/measure1065.py measure
run bgpairs $PY -I t1065/measure1065.py bgpairs
run bgstab $PY -I t990/bgstab.py --pairs $DEST/bg-pairs.txt --out $DEST/bg-rows.jsonl
run pairs $PY -I t1065/measure1065.py pairs
run sheets $PY -I t1065/measure1065.py sheets
run page $PY -I t1065/measure1065.py page
echo "STEP4_OK $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
