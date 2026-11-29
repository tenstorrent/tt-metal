#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
W=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
# wait for the running A/B (merge_chain2) to finish: its summary ends with the compare lines
until grep -q "bit-exact\|differ" /data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/tasks/bgb3iwh7s.output 2>/dev/null; do sleep 20; done
touch /tmp/tt-device.dirty   # the next run_safe_pytest resets inside the device lock
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_mix KVD3=K=2 $S/kvd_run_mesh.sh 8x4 merged_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
grep -m2 "SAFE_PYTEST.*reset" $S/merged_bench.log
cd $W && flock /tmp/tt-device.lock $PY tools/triage/check_dram_health.py --dev=all > $S/dram_health_after.txt 2>&1
echo "flagged banks after reset:"; awk -F'│' 'NF>8 && ($5+0!=0 || $6+0!=0 || $7+0!=0 || $8+0!=0) {print}' $S/dram_health_after.txt | head -5
grep -o "PVD |.*" $S/merged_bench.log
