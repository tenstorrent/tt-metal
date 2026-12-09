#!/bin/bash
# usage: run.sh "case|variant;case|variant;..."   (env RC_RPB / RC_NBUF / RC_LAUNCHES pass through)
# Retries up to 3x when tracy-capture crashes without a CSV (known capture-side flake).
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate 2>/dev/null; export TT_METAL_HOME=$PWD
D=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_dm_only_convert
for try in 1 2 3; do
  log=$(mktemp /tmp/rcbench.XXXX); ord=$(mktemp /tmp/rcorder.XXXX)
  RC_ITEMS="$1" RC_ORDER=$ord TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_rmconv.py::test_items --import-mode=prepend -s > $log 2>&1
  rc=$?
  csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
  if [ -n "$csv" ] && [ $rc -eq 0 ]; then break; fi
  if ! grep -q "tracy-capture) exited with code 3" $log; then break; fi
  echo "retry $try (tracy capture crash)"
done
grep "RC_CHECK" $log
if [ -z "$csv" ] || [ $rc -ne 0 ]; then echo "FAIL rc=$rc log=$log"; grep -v riscv-tt-elf $log | grep -E "Error|FAILED|assert|HANG|triage" | head -20; exit 1; fi
python3 $D/parse.py $ord $csv ${RC_LAUNCHES:-12} || { echo "log kept: $log"; exit 1; }
rm -f $log
