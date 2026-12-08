#!/bin/bash
# usage: run_variant.sh <label> <SWA_SPF value>   (one fresh-cache --profile run of test_spf.py + summary)
cd /data/dstoiljkovic/tt-metal-exabox
source python_env/bin/activate
D=ttnn/ttnn/operations/swa_halo_attention/perf_experiments/softmax_pass_fusion
LOG=$D/logs/$1.log
mkdir -p $D/logs
SWA_SPF="$2" scripts/run_safe_pytest.sh --profile $D/test_spf.py -s > $LOG 2>&1
grep -E "SPF_VARIANT|passed|failed|Error|error:|SAFE_PYTEST_RESULT|triage" $LOG | grep -v "riscv-tt-elf" | tail -8
R=$(grep -o "generated/profiler/reports/[0-9_]*" $LOG | tail -1)
[ -n "$R" ] && echo "REPORT $R" && python3 $D/summarize.py $R "$1"
