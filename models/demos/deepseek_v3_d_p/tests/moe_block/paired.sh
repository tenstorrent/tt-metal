set -euo pipefail
tests=models/demos/deepseek_v3_d_p/tests
T=$tests/moe_block
tt-smi -s --snapshot_no_tty >"$PROFILE_DIR/smi.json"
root=$PROFILE_DIR
export OMP_NUM_THREADS=12
area=ttnn/cpp/ttnn/operations/experimental/moe_block
gu="$area/flat_routed_expert/device/kernels/gate_up_compute.cpp"
ar="$area/routed_experts_combine/device/kernels/dataflow/accumulator_reader.cpp"
pw="$area/routed_experts_combine/device/kernels/dataflow/combine_port_writer.cpp"
mkdir -p "$root/full"
for file in "$gu" "$ar" "$pw";do cp "$file" "$root/full/$(basename "$file")";done
restore_stack() { for file in "$gu" "$ar" "$pw";do cp "$root/full/$(basename "$file")" "$file";done; }
trap restore_stack EXIT
failed=0
for leg in full legacy_mm legacy_both legacy_combine;do
    restore_stack
    if [[ $leg == legacy_mm || $leg == legacy_both ]];then cp "$T/diag/k0" "$gu";fi
    if [[ $leg == legacy_combine || $leg == legacy_both ]];then cp "$T/diag/k1" "$ar";cp "$T/diag/k2" "$pw";fi
    export PROFILE_DIR=$root/$leg
    mkdir -p "$PROFILE_DIR"
    echo "CLOCK_LEG $leg"
    sha256sum "$gu" "$ar" "$pw"
    if [[ $leg == full ]];then
        "$tests/run_subtorus_4x4_tests.sh" --timeout-s 900 --expect 1 "$tests/perf/test_moe_block_host_perf.py" -k "kimi_k3-xy4-5120-packed and not 1800" || failed=1
    fi
    bash "$T/leg.sh" 4 xy4 default 5120,10240 kimi_k3-xy4 || failed=1
done
exit "$failed"
