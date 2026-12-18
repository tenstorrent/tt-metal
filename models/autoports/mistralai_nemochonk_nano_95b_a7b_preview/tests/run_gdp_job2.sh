#!/bin/bash
# GDP stage: long decode drift (batch 16 and 1), device-profiler breakdown, prefill diagnosis + timing, matmul bench.
cd /home/ttuser/bringup-nemochonk-claude/tt-metal
M=models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
P=${GDP_PROF_DIR:-/tmp/gdp_prof}
rc=0
python $M/tests/test_gdp_decode.py --block 0 --batch 16 --steps 300 --check-every 50 --time-iters 50 || rc=1
python $M/tests/test_gdp_decode.py --block 0 --batch 1 --steps 300 --check-every 100 --time-iters 50 || rc=1
for B in 1 16; do
  rm -rf $P/b$B; mkdir -p $P/b$B
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P/b$B python $M/tests/test_gdp_decode.py --block 0 --batch $B \
     --steps 2 --check-every 2 --time-iters 12 > $P/b$B.log 2>&1 || rc=1
  echo "[prof] batch $B"; python $M/tests/gdp_profile.py $(find $P/b$B -name profile_log_device.csv | head -1)
done
python $M/tests/test_gdp_prefill.py --t1 128 --t2 96 --decode 8 --time 128,2048,8192 || rc=1
python $M/tests/bench_gdp_prefill_ops.py || rc=1
exit $rc
