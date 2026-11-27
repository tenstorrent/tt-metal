#!/bin/bash
# t769: the worker's wait (retry_when; read-only). Exit 0 once the four arms the stage verdicts need are complete
# (base and balanced 10 s quality, FF up and to_qkv LoFi 10 s speed), or chains A and B have both ended.
R=/home/smarton/fasth3/data/t769; T=/home/smarton/fasth3/tt-metal/tt-project; S=$T/state/runs/2957
if [ -e $R/out_base_f243/complete_quality ] && [ -e $R/out_balanced_f243/complete_quality ] &&
   [ -e $R/out_ffup_f243/complete_speed ] && [ -e $R/out_qkv_f243/complete_speed ]; then
  echo "t769: the four decision arms are complete"; exit 0
fi
if { [ -e $T/t769/a.done ] || [ -e $S/chain769a4.rc ]; } && { [ -e $T/t769/b.done ] || [ -e $S/chain769b.rc ]; }; then
  echo "t769: chains A and B ended"; exit 0
fi
echo "waiting on t769 chains A and B (blx04 broker): $(cat $T/t769/a.results $T/t769/b.results 2>/dev/null | wc -l) jobs ended"
exit 1
