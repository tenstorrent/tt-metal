#!/bin/bash
# t1672: copies both trees to the lane yyz2-d30u08 (CPU, disk and rsync only: no device, no lock, no build, no sudo).
#   ours: git archive of the ltx-rt tip -> <lane>/tree-<12 hex> (the build build-a29b7b89691c is there already)
#   his:  task 1445's tree of pshah/hyperflow-flash, task 1642's prebuilt main 87a83b29395d (no .git), its kernel
#         cache -> <lane>/t1672/{tree-4bf18ea1f153,main-87a83b29395d,jit}; <lane>/t1672/dit/minimax-h3: links to the
#         lane's own converted leaves (the same leaf names as his tree's on the project host)
# Usage: stage1672.sh <our commit>      Exit 0 done, 3 failed.
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; S=/home/smarton/fasth3/data/t1672/stage; A=yyz2-d30u08; F=/mnt/raid/smarton/fasth3-d30u08
C=$(git -C $G rev-parse --verify "${1:?our commit}^{commit}") || exit 3
HIS=/home/smarton/fasth3/data/t1445/tree-4bf18ea1f153; MAIN=/home/smarton/fasth3/data/t1642/main-87a83b29395d
JIT=/home/smarton/fasth3/data/t1642/jit-a
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 ionice -c2 -n7 rsync -az --partial --timeout=120 --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH")
# the lane's one shared connection stalls now and then (16:04 EST 12-09: broken pipe in the first minute): three tries
rs() { local i; for i in 1 2 3; do "${RS[@]}" "$@" && return 0; say "rsync try $i failed (rc $?)"; sleep 20; done; return 1; }
say() { echo "[stage1672] $(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
$SSH $A "test -e $F/READY && mkdir -p $F/t1672/dit/minimax-h3 $F/t1672/jit" < /dev/null || { say "$A: no READY marker"; exit 3; }
TR=tree-${C:0:12}; W=$S/$TR; CF=ttnn/tt_lib/_internal/comparison_funcs.py
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new || exit 3
  git -C $G archive $C models tests tt_py_test_utils_common $CF conftest.py pytest.ini | tar -x -C $W.new || exit 3
  echo $C > $W.new/COMMIT; rm -rf $W; mv $W.new $W
fi
rs $W $A:$F/ || { say "our tree: rsync failed"; exit 3; }
[ "$($SSH $A "cat $F/$TR/COMMIT" < /dev/null)" = $C ] || { say "our tree: $TR on $A is not $C"; exit 3; }
say "our tree $TR is on $A"
rs $HIS $A:$F/t1672/ || { say "his tree: rsync failed"; exit 3; }
say "his tree is on $A"
# main without what his tree brings (models, tests) and what no run reads; the compiler folder apart, with the lane's
# own copy of it as the base for every file that is the same (the two differ: 1464 files against 1432)
X=(); for d in .git docs tech_reports models tests tt-train infra .github runtime/sfpi; do X+=(--exclude=/main-87a83b29395d/$d); done
rs "${X[@]}" $MAIN $A:$F/t1672/ || { say "main: rsync failed"; exit 3; }
rs --copy-dest=$F/build-a29b7b89691c/runtime/sfpi/ $MAIN/runtime/sfpi/ $A:$F/t1672/main-87a83b29395d/runtime/sfpi/ ||
  { say "main's compiler folder: rsync failed"; exit 3; }
say "his prebuilt main is on $A"
# his kernel cache (6.9 G, 47,795 files) is not copied: the lane's one connection gave 0.26 MiB/s at 16:16 EST 12-09.
# His tree compiles its kernels on the lane in the first job (TT_METAL_CACHE=<lane>/t1672/jit, empty at the start).
$SSH $A "set -e; cd $F/t1672/dit/minimax-h3
for l in text_encoder vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 \
  transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9 vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
  test -e $F/cache/dit/minimax-h3/\$l; ln -sfn $F/cache/dit/minimax-h3/\$l \$l; done
cat $F/t1672/tree-4bf18ea1f153/COMMIT | cut -c1-12; du -sh $F/t1672/main-87a83b29395d | tr '\n' ' '; nproc
date > $F/t1672/DONE-stage1672" < /dev/null || { say "the links or the listing failed"; exit 3; }
say "DONE"
