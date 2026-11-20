#!/bin/bash
# t701 device job (FastH3 task #701): 10Eros H3 as sulphur serves it, one arm per job, on blx06
# through its broker. Jobs: cold (new arm, warms the caches), base, new. The three files the change
# touches are installed from arm/<arm>/ at the start; build, env and caches are the same for both arms.
set -u
J=${1:?job: cold|base|new (a digit suffix reruns one: cold2)}
P=/home/smarton/fasth3/tt-metal
W=$P/tt-project/worktrees/t701
D=$P/tt-project/t701
R=/home/smarton/fasth3/data/t701
T0=$(date +%s)
END=$((T0 + ${T701_BUDGET:-1180}))
say() { echo "[t701 $(date +%H:%M:%S)] $*"; }

FULL=w:A:100,a0:A:0,a1:A:1,a2:A:2,a3:A:3,b2:B:2,a0r:A:0,c4:C:4,a0s:A:0,c5:C:5,a1r:A:1,c4r:C:4
case $J in
cold*) ARM=new PLAN=w:A:100,a0:A:0,a1:A:1,b2:B:2,c4:C:4,c5:C:5 COLD=1 MP4= ;;
base*) ARM=base PLAN=$FULL COLD=0 MP4= ;;
new*) ARM=new PLAN=$FULL COLD=0 MP4=a1 ;;
*) say "unknown job $J"; exit 2 ;;
esac

pct=$(df --output=pcent /home | tail -1 | tr -dc 0-9)
[ "$pct" -le 85 ] || { say "/home at $pct%: refusing to run"; exit 5; }
used=$(timeout 120 du -sx --block-size=1G /home/smarton/fasth3/data 2>/dev/null | cut -f1)
[ "${used:-0}" -le 700 ] || { say "~/fasth3/data at ${used}G: refusing to run"; exit 5; }
[ "$(cat $W/T701_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "tree is not at $(cat $D/COMMIT)"; exit 4; }
for f in /home/smarton/models/minimax-h3/transformer \
  /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors \
  $W/build_Release/lib $W/ttnn/ttnn/_ttnn.so $R/dit_cache/eros; do
  [ -e "$f" ] || { say "missing $f"; exit 3; }
done

DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t701_drive.py
install_arm() { # temp file + rename: nothing reads a half-written module
  local f
  while read -r _ f; do
    cp "$D/arm/$1/$f" "$W/$f.t701" && mv "$W/$f.t701" "$W/$f" || return 1
  done < "$D/arm/$1.sha256"
  (cd $W && sha256sum -c --quiet "$D/arm/$1.sha256")
}
trap 'rm -f "$DRV"; install_arm new > /dev/null' EXIT
install_arm $ARM || { say "arm $ARM did not install"; exit 4; }
say "job $J: arm $ARM installed and verified; plan $PLAN"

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

OUT=$R/out_$J
rm -rf $OUT
mkdir -p $OUT/home $R/tmp $R/jit
cd $OUT
export HOME=$OUT/home T701_OUT=$OUT T701_PLAN=$PLAN T701_COLD=$COLD T701_MP4=$MP4
cp $D/test_t701_drive.py $DRV

child=
trap '[ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
left=$((END - $(date +%s)))
T701_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) \
  python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left - 45)) \
  "$DRV::test_t701_eros" > >(tee -a $OUT/run.log) 2>&1 &
child=$!
wait $child
rc=$?
[ $rc -gt 128 ] && { wait $child; rc=$?; }

grep -aE '^\[t701\]|denoise breakdown|[0-9]+ (passed|failed|error)' $OUT/run.log > $OUT/key.txt
echo "chips=$(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")" >> $OUT/key.txt
say "job $J ended rc=$rc after $(($(date +%s) - T0))s; $(ls $OUT/gen_*.json 2>/dev/null | wc -l) gens; $(tail -1 $OUT/key.txt)"
exit $rc
