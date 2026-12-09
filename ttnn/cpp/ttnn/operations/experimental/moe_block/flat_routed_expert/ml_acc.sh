#!/bin/bash
F=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
for e in "$@"; do
  env $e TT_METAL_WATCHER=1 TT_METAL_LLK_ASSERTS=1 TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS=1 PYTHONPATH=$F:. timeout 1500 scripts/run_safe_pytest.sh --run-all $F/ml_acc.py -q > ml_acc.log 2>&1
  echo "$e: $(grep -a 'ACCURACY' ml_acc.log | sed 's/.*ACCURACY //;s/mistral_large-8x4-//' | tr '\n' ';') $(grep -a ' passed\| failed' ml_acc.log | tail -1)"
done
