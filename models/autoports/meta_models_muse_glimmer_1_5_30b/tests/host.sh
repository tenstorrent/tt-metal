#!/bin/bash
# The host-only tests (fake ttnn, no boards), every test a process of its own, 5 at a time: about half a minute. Exit 1 if one does not pass.
# --noconftest: the repository's conftest.py imports the real ttnn, which takes the boards.
cd "$(dirname "$0")/../../../.."; export M=models/autoports/meta_models_muse_glimmer_1_5_30b HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export HF_HOME=${HF_HOME:-$HOME/bringup-muse-opus56/hf} PYTHONPATH=$PWD/$M/serve/fake_ttnn:$PWD/$M/serve:$PWD:$PWD/$M/tests OUT=$(mktemp -d)
one() { l=$(mktemp -p $OUT); timeout 160 python_env/bin/python -m pytest --noconftest -q "$1" > $l 2>&1; r=$?
  echo "$([ $r = 0 ] && echo ok || echo "FAILED rc=$r, log $l") ${1##*/} $(grep -aoE '[0-9]+ (passed|failed|error).* in [0-9.]+s' $l | tail -1)"; }
export -f one
T=$(python_env/bin/python -m pytest --noconftest --collect-only -q -o addopts= $M/tests/test_speculator_host.py $M/tests/test_adapter_host.py $M/tests/test_draft_blocks.py $M/tests/test_decode_blocks.py $M/tests/test_packing_host.py 2>/dev/null | grep -a "::")
[ -n "$T" ] || { echo "FAILED: no tests collected"; exit 1; }
echo "$T" | xargs -d '\n' -P 5 -I{} bash -c 'one "$1"' _ {} | tee $OUT/all
! grep -q FAILED $OUT/all && [ $(wc -l < $OUT/all) = $(echo "$T" | wc -l) ]
