#!/bin/bash
# usage: ml_steady.sh "ENV=.." ... -> us an expert at 128/256/512 rows (steady, pin 0), Mistral
F=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
cd /localdev/mstaletovic/tt-metal
for e in "$@"; do
  env $e DS_VARIANTS=p0:pin=0 DS_MODEL=mistral_large DS_STEADY=1 DS_ROWS=128,256,512 PYTHONPATH=$F:. timeout 900 scripts/run_safe_pytest.sh --run-all $F/ds41_util.py -q > ml_st.log 2>&1
  echo "$e: $(grep -a STEADY ml_st.log | sed 's/.*rows [0-9]*: \([0-9.]*\).*/\1/' | awk '{a[NR]=$1}END{if(NR==6)for(i=1;i<=3;i++)printf "%.1f ",(a[i+3]-a[i])/8; else print "FAIL"}')"
done
