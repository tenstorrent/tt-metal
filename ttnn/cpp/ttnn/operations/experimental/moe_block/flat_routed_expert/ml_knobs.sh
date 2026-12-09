#!/bin/bash
D=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
for cfg in "$@"; do
  env $cfg DS_MODEL=mistral_large DS_ROUTINGS=uniform DS_CHUNKS=2048,4096,8192,16384 PYTHONPATH=$D:. timeout 900 scripts/run_safe_pytest.sh --run-all $D/ds41_util.py -q > ml_tmp.log 2>&1
  echo "$(printf '%-34s' "${cfg:-base}") $(grep -a 'DS41 WHOLE' ml_tmp.log | sed 's/.*base: \([0-9.]*\) us.*/\1/' | tr '\n' ' ')"
done
