#!/bin/bash
# GDP stage device tests in one device job: decode (teacher-forced drift) then prefill (+decode continuation).
cd /home/ttuser/bringup-nemochonk-claude/tt-metal
M=models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
rc=0
python $M/tests/test_gdp_decode.py ${DEC_ARGS:---block 0 --batch 1 --steps 20 --check-every 10} || rc=1
[ -n "$PREFILL_ARGS" ] && { python $M/tests/test_gdp_prefill.py $PREFILL_ARGS || rc=1; }
exit $rc
