#!/bin/bash
# usage: run_variant.sh <label> <SWA_SPF2 value>   (one fresh-cache --profile run of test_spf2.py + summary)
cd /data/dstoiljkovic/tt-metal-exabox
source python_env/bin/activate
D=ttnn/ttnn/operations/swa_halo_attention/perf_experiments/softmax_pass_fusion2
LOG=$D/logs/$1.log
mkdir -p $D/logs
SWA_SPF2_CHUNK="$3" SWA_SPF2="$2" scripts/run_safe_pytest.sh --profile $D/test_spf2.py -s > $LOG 2>&1
grep -E "SPF2_VARIANT|SPF2_VS|SPF2_CHUNK|passed|failed|Error|error:|SAFE_PYTEST_RESULT|triage" $LOG | grep -v "riscv-tt-elf" | tail -8
R=$(grep -o "generated/profiler/reports/[0-9_]*" $LOG | tail -1)
[ -n "$R" ] && echo "REPORT $R" && python3 $D/summarize.py $R "$1"
