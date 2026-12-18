#!/bin/bash
# GDP round 6: role inside a FusedProgram (feeder/sink; batch 1, 16 x upc 2, 8 x upc 1), standalone profile (batch 1,
# 16) and 300-step drift at batch 1 after the rows-0..3 SFPU passes and the NoC item build.
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
M=models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
P=${GDP_PROF_DIR:-/tmp/gdp_prof}
rc=0
python $M/tests/test_gdp_role.py --batch 1 --steps 30 --time-iters 5 || rc=1
python $M/tests/test_gdp_role.py --batch 16 --upc 2 --steps 30 --time-iters 5 || rc=1
python $M/tests/test_gdp_role.py --batch 8 --upc 1 --steps 20 || rc=1
for B in 1 16; do
  rm -rf $P/b$B; mkdir -p $P/b$B
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P/b$B python $M/tests/test_gdp_decode.py --block 0 --batch $B \
     --steps 4 --check-every 4 --time-iters 12 > $P/b$B.log 2>&1 || rc=1
  grep "\[gdp\]" $P/b$B.log
  echo "[prof] batch $B"; python $M/tests/gdp_profile.py $(find $P/b$B -name profile_log_device.csv | head -1)
done
python $M/tests/test_gdp_decode.py --block 0 --batch 1 --steps 300 --check-every 100 --time-iters 50 || rc=1
python $M/tests/test_gdp_prefill.py --t1 128 --t2 96 --decode 16 --time 2048,8192 || rc=1
exit $rc
