set -euo pipefail
tests=models/demos/deepseek_v3_d_p/tests
export CLKTOOLS="$PWD/$tests/moe_block" OMP_NUM_THREADS=12
root="$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$root/smi.json"
failed=0
for sz in 10240 2560 5120;do
  for leg in pr2 stack;do
    unset GLM_PR2
    if [[ $leg == pr2 ]];then export GLM_PR2=1;fi
    export PROFILE_DIR="$root/ku-$leg-ci-$sz"
    mkdir -p "$PROFILE_DIR"
    echo "UNIT_LEG $leg $sz"
    bash "$CLKTOOLS/leg.sh" 4 xy4 default "$sz" kimi_k3_1-xy4 || failed=1
  done
done
exit "$failed"
