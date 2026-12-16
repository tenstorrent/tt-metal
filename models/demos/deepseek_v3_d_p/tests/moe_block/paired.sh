set -euo pipefail
tests=models/demos/deepseek_v3_d_p/tests
export CLKTOOLS="$PWD/$tests/moe_block" OMP_NUM_THREADS=12
root="$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$root/smi.json"
failed=0
for which in glm53:10240:default kimi_k3_1:2560:default glm53:2560:default kimi_k3_1:10240:default glm53:10240:hot glm53:10240:uniform;do
    IFS=: read -r model sz gate <<<"$which"
    order="ordinary dbank drisc oseat"
    if [[ $model == kimi_k3_1 || $gate == hot ]]; then order="drisc oseat ordinary dbank";fi
    for leg in $order;do
        export DR_ENABLE=0 FLAT_SEAT_ASSIGNMENT=0
        if [[ $leg == drisc || $leg == dbank ]];then export DR_ENABLE=1;fi
        if [[ $leg == drisc || $leg == oseat ]];then export FLAT_SEAT_ASSIGNMENT=1;fi
        export PROFILE_DIR="$root/ku-$leg-$model-$sz-$gate"
        mkdir -p "$PROFILE_DIR"
        echo "UNIT_LEG $leg $model $sz $gate"
        bash "$CLKTOOLS/leg.sh" 4 xy4 "$gate" "$sz" "$model-xy4" || failed=1
    done
done
exit "$failed"
