#!/bin/bash
# t716 device job (FastH3 task #716, user #796): 10Eros H3 as sulphur serves it, on blx06 through its
# broker. One job: the control call and the 8-thread cap alternate on the same (shape, seed) pairs.
# The two files of the change are installed into t701's staged tree (machine change #5605, at
# e6de7f07de2 since #5626) from arm/fix/ at the start and put back from arm/orig/ at the end.
set -u
J=${1:?job key (ab; a digit suffix reruns it: ab2)}
P=/home/smarton/fasth3/tt-metal
W=$P/tt-project/worktrees/t701
D=$P/tt-project/t716
R=/home/smarton/fasth3/data/t701
T0=$(date +%s)
END=$((T0 + ${T716_BUDGET:-1000}))
say() { echo "[t716 $(date +%H:%M:%S)] $*"; }

# Two unscored warm-ups (both shapes), then 12 blocks of A ctl, B fix, A fix, B ctl: shapes alternate, so
# every request rebuilds the preamble, and each (shape, seed) runs once per mode.
PLAN=w:A:100:w,w2:B:101:w
for k in $(seq 0 $((${T716_BLOCKS:-12} - 1))); do
  b=$((k + 2))
  PLAN=$PLAN,a${k}c:A:$k:c,b${b}f:B:$b:f,a${k}f:A:$k:f,b${b}c:B:$b:c
done

pct=$(df --output=pcent /home | tail -1 | tr -dc 0-9)
[ "$pct" -le 85 ] || { say "/home at $pct%: refusing to run"; exit 5; }
used=$(timeout 120 du -sx --block-size=1G /home/smarton/fasth3/data 2>/dev/null | cut -f1)
[ "${used:-0}" -le 700 ] || { say "~/fasth3/data at ${used}G: refusing to run"; exit 5; }
[ "$(cat $W/T701_COMMIT 2>/dev/null)" = 80f95488283 ] || { say "tree is not t701's staged tree"; exit 4; }
(cd $W && sha256sum -c --quiet $D/tree.sha256 && sha256sum -c --quiet $D/arm/orig.sha256) ||
  { say "tree is not at e6de7f07de2 (ltx-rt's tip, the change's parent)"; exit 4; }
for f in /home/smarton/models/minimax-h3/transformer \
  /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors \
  $W/build_Release/lib $W/ttnn/ttnn/_ttnn.so $R/dit_cache/eros $P/tt-project/t701/h3_serving_guard.py; do
  [ -e "$f" ] || { say "missing $f"; exit 3; }
done
# sulphur's worker pins itself to the lowest hardware thread of every core (reexec_pinned, worker.py)
PIN=$(python3 -c "
import glob, os
allowed = os.sched_getaffinity(0)
cores = {}
for f in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list'):
    sib = [c for part in open(f).read().strip().split(',') for c in range(int(part.split('-')[0]), int(part.split('-')[-1]) + 1)]
    sib = sorted(c for c in sib if c in allowed)
    if sib:
        cores[sib[0]] = 1
print(','.join(map(str, sorted(cores))))
")
[ -n "$PIN" ] || { say "no CPU list to pin to"; exit 3; }

DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t716_drive.py
install_arm() { # temp file + rename: nothing reads a half-written module
  local f
  while read -r _ f; do
    cp "$D/arm/$1/$f" "$W/$f.t716" && mv "$W/$f.t716" "$W/$f" || return 1
  done < "$D/arm/$1.sha256"
  (cd $W && sha256sum -c --quiet "$D/arm/$1.sha256")
}
trap 'rm -f "$DRV"; install_arm orig > /dev/null || echo "[t716] RESTORE FAILED: $W is not back at arm orig"' EXIT
install_arm fix || { say "arm fix did not install"; exit 4; }
say "job $J: arm fix ($(cat $D/COMMIT | cut -c1-11)) installed and verified; pinned to CPUs $PIN; plan $PLAN"

source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# 10Eros H3 as sulphur serves it (t697's env)
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export TT_METAL_CACHE=$R/jit

OUT=$R/out_t716_$J
rm -rf $OUT
mkdir -p $OUT/home $R/tmp $R/jit
cd $OUT
export HOME=$OUT/home T716_OUT=$OUT T716_PLAN=$PLAN
cp $D/test_t716_drive.py $DRV

child=
trap '[ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
left=$((END - $(date +%s)))
T716_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) taskset -c $PIN \
  python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left - 45)) \
  "$DRV::test_t716_eros" > >(tee -a $OUT/run.log) 2>&1 &
child=$!
wait $child
rc=$?
[ $rc -gt 128 ] && { wait $child; rc=$?; }

grep -aE '^\[t716\]|denoise breakdown|[0-9]+ (passed|failed|error)' $OUT/run.log > $OUT/key.txt
echo "chips=$(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")" >> $OUT/key.txt
say "job $J ended rc=$rc after $(($(date +%s) - T0))s; $(ls $OUT/gen_*.json 2>/dev/null | wc -l) gens; $(tail -1 $OUT/key.txt)"
exit $rc
