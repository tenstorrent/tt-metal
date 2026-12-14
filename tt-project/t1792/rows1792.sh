#!/bin/bash
# rows1792.sh put | cmp CASE | own CASE | small CASE | clips CASE | all CASE   (task 1792; CASE: text, fl, text4, fl4)
# The rows of our Flash port against the authors' CPU reference, made where the files are: the per-forward dumps
# (0.5 GB a case) stay on yyz2-c21u08 and are compared there; only clips, records and the rows come back.
#   put         copy cmp1792.py to /mnt/raid/smarton/fasth3-t1792/cmp/ (ttp copy rsync, a few KB)
#   cmp CASE    on the box, nice 19 with 2 threads: cmp1792.py on dev-out/<case> against the reference folder with
#               the forwards it has so far (a missing forward prints "-"); the text is printed and kept as
#               cmp/<case>-forwards.txt beside its jsonl
#   small CASE  fetch the small files: the device job's rows.jsonl, logs, clips and clip records (no .npy, no raw
#               frames) to dev-<case>-s42/, the reference's clip, record and progress to ref-<case>-s42/, the cmp
#               rows to rows/
#   clips CASE  here, through fasth3-cpu: clipcmp1792.py for each arm's clip against the authors' clip
#               (rows/<case>-clip-<arm>/); needs `small CASE` first and the reference's authors-export.mp4
#   all CASE    cmp, small, clips in turn
# Locks, on the project host: ttp lock --cpu yyz2-c21u08 -- bash tt-project/t1792/rows1792.sh put | cmp CASE | small CASE
# (clips touches no box). Nothing here opens a device.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
RS=(rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=20")
TTP=$R/tt-project/harness/bin/ttp
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
usage() { echo "usage: rows1792.sh put | cmp CASE | small CASE | clips CASE | all CASE   (CASE: text, fl, text4, fl4)"; exit 2; }
setcase() {
  C=${1:-}
  case $C in
  text)  KIND=text; FW=6; REF=ref-text-s42; ARMS="dense t2 nv" ;;
  fl)    KIND=fl;   FW=6; REF=ref-fl-s42; ARMS="dense t2 nv" ;;
  text4) KIND=text; FW=4; REF=ref-text-s42-f4; ARMS="dense s23 s24" ;;
  fl4)   KIND=fl;   FW=4; REF=ref-fl-s42-f4; ARMS="dense s23 s24" ;;
  *) usage ;;
  esac
}
do_cmp() {
  timeout 280 $SSH $A "cd $TB && [ -s cmp/cmp1792.py ] || { echo 'no cmp/cmp1792.py on the box: run put first'; exit 3; }
[ -d dev-out/$C ] || { echo 'no dev-out/$C on the box'; exit 3; }
[ -d $REF ] || { echo 'no $REF on the box yet'; exit 3; }
nice -n 19 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 venv/bin/python -I cmp/cmp1792.py --dev dev-out/$C --ref $REF --case $KIND \
  --forwards $FW --arms ${ARMS// /,} --noise noise-$KIND-s42 --out cmp/$C-forwards.jsonl > cmp/$C-forwards.txt.new 2>&1; rc=\$?
mv cmp/$C-forwards.txt.new cmp/$C-forwards.txt; cat cmp/$C-forwards.txt; echo \"cmp $C: rc \$rc, reference DONE \$(ls $REF/DONE 2> /dev/null | wc -l)\"; exit \$rc"
}
do_own() {
  # before a case's reference exists: our sparse arms against our own dense arm (the reference columns print "-")
  timeout 280 $SSH $A "cd $TB && mkdir -p cmp/no-ref && nice -n 19 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 venv/bin/python -I cmp/cmp1792.py \
  --dev dev-out/$C --ref cmp/no-ref --case $KIND --forwards $FW --arms ${ARMS// /,} --noise noise-$KIND-s42 --out cmp/$C-own.jsonl > cmp/$C-own.txt 2>&1; rc=\$?
grep -E 'against our own dense arm|Traceback|Error' cmp/$C-own.txt | cut -c1-400; echo \"own $C: rc \$rc\"; exit \$rc"
}
do_small() {
  mkdir -p $D/dev-$C-s42 $D/ref-$C-s42 $D/rows
  $TTP copy -- "${RS[@]}" --exclude='*.npy' --exclude='*.yuv' --exclude=frames/ --exclude=tmp/ --exclude=noise/ --exclude=pid \
    $A:$TB/dev-out/$C/ $D/dev-$C-s42/
  $TTP copy -- "${RS[@]}" --include='authors-export.mp4' --include='record.json' --include='progress.jsonl' --include='DONE' \
    --exclude='*' $A:$TB/$REF/ $D/ref-$C-s42/
  $TTP copy -- "${RS[@]}" --include="$C-forwards.*" --exclude='*' $A:$TB/cmp/ $D/rows/
  echo "small $C: device rows $(grep -c . $D/dev-$C-s42/rows.jsonl 2> /dev/null || true), clips $(ls $D/dev-$C-s42/run/*.mp4 2> /dev/null | wc -l), reference clip $(ls $D/ref-$C-s42/authors-export.mp4 2> /dev/null | wc -l), DONE $(ls $D/ref-$C-s42/DONE 2> /dev/null | wc -l)"
}
do_clips() {
  [ -s $D/ref-$C-s42/authors-export.mp4 ] || { echo "clips $C: no reference clip yet in $D/ref-$C-s42"; exit 3; }
  START=(); [ $KIND != fl ] || START=(--start $D/in/ex4-first.png)
  for arm in $ARMS; do
    # the arm's clip: the name its row in rows.jsonl gives
    clip=$(python3 -I - $D/dev-$C-s42/rows.jsonl $arm <<'EOF'
import json, sys
name = ""
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("arm") == sys.argv[2]:
        name = r.get("clip") or ""  # a later line for an arm replaces the earlier one
print(name)
EOF
)
    f=$D/dev-$C-s42/run/$clip.mp4
    [ -n "$clip" ] && [ -s $f ] || { echo "clips $C $arm: no clip ($clip)"; continue; }
    $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/clipcmp1792.py --ref $D/ref-$C-s42/authors-export.mp4 --ours $f \
      ${START[@]+"${START[@]}"} --label "$C $arm" --out $D/rows/$C-clip-$arm > $D/rows/$C-clip-$arm.txt 2>&1 \
      || echo "clips $C $arm: clipcmp1792.py failed (see $D/rows/$C-clip-$arm.txt)"
    grep -E "^FINAL|flicker|luma" $D/rows/$C-clip-$arm.txt | cut -c1-400 || true
  done
}
case ${1:-} in
put)
  timeout 60 $SSH $A "mkdir -p $TB/cmp"
  $TTP copy -- "${RS[@]}" $X/cmp1792.py $A:$TB/cmp/
  timeout 60 $SSH $A "sha256sum $TB/cmp/cmp1792.py | cut -c1-16"; sha256sum $X/cmp1792.py | cut -c1-16 ;;
cmp)   setcase "${2:-}"; do_cmp ;;
own)   setcase "${2:-}"; do_own ;;
small) setcase "${2:-}"; do_small ;;
clips) setcase "${2:-}"; do_clips ;;
all)   setcase "${2:-}"; do_cmp || echo "cmp $C: rc $?"; do_small; do_clips ;;
*) usage ;;
esac
