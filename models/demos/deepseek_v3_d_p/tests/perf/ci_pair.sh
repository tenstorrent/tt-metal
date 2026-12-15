set -euo pipefail
T=models/demos/deepseek_v3_d_p/tests
export CLKTOOLS="$PWD/$T/perf" OMP_NUM_THREADS=12
root=$PROFILE_DIR
tt-smi -s --snapshot_no_tty >"$root/smi.json"
failed=0
for first in 29 19; do
    legs="pr2 stack"
    if [[ $first = 19 ]];then legs="stack pr2";fi
    for leg in $legs;do
        unset GLM_PR2
        if [[ $leg = pr2 ]];then export GLM_PR2=1;fi
        export FIRST=$first PROFILE_DIR="$root/$first-$leg"
        mkdir -p "$PROFILE_DIR"
        echo "STAGE_CLOCK $first $leg"
        "$T/run_subtorus_4x4_tests.sh" --timeout-s 1000 "$T/perf/test_clock_stage.py" -s 2>&1 |tee "$PROFILE_DIR/driver.log" || failed=1
    done
done
exit "$failed"
