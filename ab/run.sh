#!/bin/bash
# ab/run.sh qb2|p150: op timings of four versions of the Blackhole matmul kernels on one machine. Host code is the
# same in all of them, so each version is its kernel files copied over the tree, with a kernel cache of its own.
# main: 4f374aa9ede; 71492: that PR; ours: #71656 with the four-slot MVMUL order in the row MOP above LoFi; both.
# In CI the kernels are compiled from the installed wheel, not from the checkout, so that is where they are copied.
cd "${TT_METAL_HOME:?}" || exit 1
ROOT=${TT_METAL_RUNTIME_ROOT:-$(python -c "import importlib.util as u, pathlib as p; d = p.Path(u.find_spec(\"ttnn\").origin).resolve().parent; print(d if \"-packages\" in str(d) else d.parent.parent)")}
LLK=tt_metal/tt-llk/tt_llk_blackhole/llk_lib
echo "AB root $ROOT"
O=tests/ttnn/unit_tests/operations
case $1 in
qb2) V="main both 71492 ours main"; T=("$O/ccl/blackhole_CI/box/nightly/test_matmul_reduce_scatter_prefill_perf_bh.py -k not(ring_ring_4x4_perf)" "tests/ttnn/nightly/unit_tests/operations/matmul/test_matmul_dram_sharded_mesh_placement_perf.py" "$O/experimental/all_to_all_matmul/test_all_to_all_matmul_perf_bh.py") ;;
p150) V="main both 71492 ours main"; T=("$O/experimental/moe_block/flat_routed_expert/test_flat_routed_expert_checks.py -k test_flat_expert_perf" "tests/ttnn/nightly/unit_tests/operations/experimental/indexer_score/test_indexer_score.py -k math_util") ;;
esac
n=0
for v in $V; do
    n=$((n + 1))
    (cd ab/$v && find . -type f) | while read -r f; do
        [ -f "$ROOT/$f" ] && cp "ab/$v/$f" "$ROOT/$f" && cmp -s "ab/$v/$f" "$ROOT/$f" || { echo "AB not in the tree: $f"; exit 1; }
    done || exit 1
    echo "AB $n $v $(cat $ROOT/$LLK/llk_math_matmul.h $ROOT/$LLK/llk_unpack_AB_matmul.h | md5sum | cut -c1-8) $(date +%T)"
    for t in "${T[@]}"; do
        TT_METAL_CACHE=/tmp/ab-cache-$v timeout 1500 pytest $t -s --timeout=600 > /tmp/ab.log 2>&1
        rc=$?
        grep -aE "PERF|perf|math util|median|MEAN|device time| us" /tmp/ab.log | grep -aE "INFO|AssertionError" | sed -E "s/^.* - /AB $n $v | /" | cut -c1-260
        echo "AB $n $v rc=$rc $(tail -1 /tmp/ab.log | cut -c1-200)"
        echo "AB $n $v compiled from the swapped files: $(grep -rlF --include="*.d" --include="*.dephash" "$ROOT/$LLK/llk_math_matmul.h" /tmp/ab-cache-$v 2>/dev/null | wc -l) kernels, from elsewhere: $(grep -rhoE --include="*.d" --include="*.dephash" "/[^ ]*/llk_math_matmul.h" /tmp/ab-cache-$v 2>/dev/null | grep -vcF "$ROOT/")"
        [ $rc -gt 1 ] && tail -40 /tmp/ab.log | cut -c1-300
    done
done
exit 0
