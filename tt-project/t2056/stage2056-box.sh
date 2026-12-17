#!/bin/bash
# Task 2056: put the lane job's own files on yyz2-c21u08 (CPU only, no device, no weights, no caches, no tree: the
# job runs on task 2054's tree-d6bd9cd803a3 and build-91b739f8f40b there, read only):
#   ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2056/stage2056-box.sh
# job/ (driver, fasth3_ab.py, body), in/ (home.png and prompt.txt of task 1912: copied on the box from the lane's
# t2054/in when both are there, else from blx04; about 0.9 MB), job.env (the lane's build as TT_METAL_HOME; send.sh
# wants it), out/lx, out/hf, tmp, cwd.
# Then reads back: hashes against the local files, the body's and the driver's syntax, the collect-only check of the
# driver for lx and hf with the job's env, the weight cache leaves of the two adapters, the free room.
# Exit: 0 staged and both checks collected the test, 3 a file or the lane's tree, build or an adapter is missing,
# 5 /mnt/raid is under its 201 GiB floor, 6 hashes differ or a check failed, 7 a copy failed.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2056; H=tt-project/t2056; D=/home/smarton/fasth3/data/t1912/in
A=$T/models/lightx2v-h3-turbo; FLOOR=205824 # MiB: 201 GiB
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
SCP="scp -q -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2056.py $H/fasth3_ab.py $H/run2056-box.sh"
I="$D/home.png $D/prompt.txt"
RF="job/drive2056.py job/fasth3_ab.py job/run2056-box.sh"; RI="in/home.png in/prompt.txt"
lsum() { sha256sum "$@" | cut -c1-16 | tr '\n' ' '; }
rsum() { $SSH $BOX "cd $Q && sha256sum $* | cut -c1-16 | tr '\n' ' '"; }
for f in $F $I; do [ -s $f ] || { echo "stage2056: missing $f"; exit 3; }; done
bash -n $H/run2056-box.sh || { echo "stage2056: run2056-box.sh does not parse"; exit 6; }
$SSH $BOX "for f in $T/tree-d6bd9cd803a3/COMMIT $T/tree-d6bd9cd803a3/pytest.ini $T/build-91b739f8f40b/build_Release/lib $T/venv/bin/python $T/models/minimax-h3 $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors $A/minimax_h3_hyperflow_8step_v1.0.safetensors; do [ -e \$f ] || { echo \"the lane lacks \$f\"; exit 3; }; done" \
  || { echo "stage2056: the lane lacks its tree, build or an adapter file, or gave no answer"; exit 3; }
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/out/lx $Q/out/hf $Q/out/lx-b10 $Q/out/hf-b10 $Q/tmp $Q/cwd && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2056: folders or job.env failed"; exit 7; }
$SCP $F $BOX:$Q/job/ || { echo "stage2056: scp job failed"; exit 7; }
# the inputs: the lane's own copy when it has one with our bytes, else from blx04
SRC=$($SSH $BOX "if [ -s $T/t2054/in/home.png ] && [ -s $T/t2054/in/prompt.txt ]; then cp -f $T/t2054/in/home.png $T/t2054/in/prompt.txt $Q/in/ && echo lane; else echo none; fi")
if [ "$SRC" != lane ] || [ "$(lsum $I)" != "$(rsum $RI)" ]; then
  SRC=blx04
  $SCP $I $BOX:$Q/in/ || { echo "stage2056: scp in failed"; exit 7; }
fi
LOCAL=$(lsum $F $I); REMOTE=$(rsum $RF $RI)
[ "$LOCAL" = "$REMOTE" ] || { echo "stage2056: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage2056: 5 files on $BOX:$Q (inputs from $SRC), hashes equal ($LOCAL)"
# the checks: the body's file checks (inputs, tree, build, adapter, leaf), then pytest collects the test for each
# model (imports the tree; opens no device)
$SSH $BOX "bash -s -- $T $Q $FLOOR" << 'EOF'
T=$1; Q=$2; FLOOR=$3; bad=0
cd $Q || exit 6
bash -n job/run2056-box.sh && echo "body syntax ok" || bad=6
$T/venv/bin/python -I -c 'import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print("python syntax ok")' job/drive2056.py job/fasth3_ab.py || bad=6
echo "tree $(cut -c1-12 $T/tree-d6bd9cd803a3/COMMIT); job.env: $(cut -c1-120 job.env)"
for m in lx hf; do
  nice -n 19 timeout 240 bash job/run2056-box.sh $m 570 check > tmp/check-$m.log 2>&1; c=$?
  echo "collect $m: rc $c, $(grep -c 'test_t2056' tmp/check-$m.log) line(s) name test_t2056: $(tail -n 2 tmp/check-$m.log | tr '\n' ' ' | cut -c1-200)"
  [ $c = 0 ] || { bad=6; tail -n 12 tmp/check-$m.log | cut -c1-240; }
  rm -f tmp/check-$m.log
done
echo "leaves: $(cd $T/cache/dit/minimax-h3 && ls -d transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_*/[!.]*/ transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_*/[!.]*/ 2>&1 | tr '\n' ' ')"
FREE=$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9)
echo "/mnt/raid free $FREE MiB ($((FREE / 1024)) GiB); the floor is $FLOOR MiB (201 GiB)"
[ "${FREE:-0}" -ge $FLOOR ] || { [ $bad != 0 ] || bad=5; }
exit $bad
EOF
c=$?
[ $c = 0 ] || { echo "stage2056: a check on the lane failed (code $c)"; exit $c; }
echo "stage2056: staged; the collect-only check passed for lx and hf"
