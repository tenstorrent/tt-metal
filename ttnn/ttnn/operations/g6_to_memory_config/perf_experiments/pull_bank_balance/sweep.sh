#!/bin/bash
# sweep.sh <case>... : stock, baseline copy and the recommended variant, one run each, alternating the order per case.
E=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip1/ttnn/ttnn/operations/g6_to_memory_config/perf_experiments/pull_bank_balance
REC=MOVERS_PER_OWNER=2,PULL_SPLIT=share,BANK_LOOKUP=hint,PULL_WINDOW_CHUNK=1,PULL_WINDOW_TRIDS=4
i=0
for c in "$@"; do
  if [ $((i % 2)) -eq 0 ]; then
    timeout 900 $E/run.sh sw_stock $c stock; timeout 900 $E/run.sh sw_base $c new; timeout 900 $E/run.sh sw_rec $c new $REC
  else
    timeout 900 $E/run.sh sw_rec $c new $REC; timeout 900 $E/run.sh sw_base $c new; timeout 900 $E/run.sh sw_stock $c stock
  fi
  i=$((i + 1))
done
