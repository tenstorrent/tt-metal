set -euo pipefail
export REPLAY_SPACING=1
tests=models/demos/deepseek_v3_d_p/tests
export CLKTOOLS="$PWD/$tests/moe_block" OMP_NUM_THREADS=12
root="$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$root/smi.json"
failed=0
for sz in 10240 5120;do
 for model in kimi_k3_1 glm53;do
  if [[ "$sz" == 5120 && "$model" == glm53 ]];then continue;fi
  for leg in drisc ordinary;do
    export DR_ENABLE=0
    if [[ $leg == drisc ]];then export DR_ENABLE=1;fi
    export PROFILE_DIR="$root/ku-$leg-$model-$sz"
    mkdir -p "$PROFILE_DIR"
    echo "UNIT_LEG $leg $model $sz"
    bash "$CLKTOOLS/leg.sh" 4 xy4 default "$sz" "$model-xy4" || failed=1
    test -s "$PROFILE_DIR/spacing.json" || failed=1
  done
 done
done
exit "$failed"
