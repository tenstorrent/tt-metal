#!/bin/bash
# FastH3 task 1526, blx04 side: lay on yyz2-d35u08 what the six device jobs of t1526/chain1526d.sh need.
#   stage1526d.sh ship     tasks/t1526/ (arm1526d.sh, the six d-<arm>.sh wrappers, the driver, the cases, the
#                          telemetry plugin, head.sha256) and tree-4c8f8bd1563f (the head's Python side). A rerun
#                          sends only what changed. Exit 0 all there and proven, 1 not yet (run it again).
#   stage1526d.sh status   what is on the box (sizes), the six `arm1526d.sh <arm> check` lines, the lane's jobs
# The tree: the lane laid tree-ddc859a8060c as a copy of the built tree's Python side with the files that differ
# laid over it. Here one rsync does both: --copy-dest takes every file that equals the built tree's from
# tt-metal-74d30a3909cd on the box, so only the 17 files that differ travel. COMMIT is written last, after the
# box's copy is proven (file count and the sha256 of the 17 files), so a part-sent tree is never taken for whole.
# Host CPU only on both sides; no device is opened. Every ssh and rsync goes under `ttp lock --shared` with a time
# limit and starts only when it ends before the next minute of the hour that ends in 7 (stage1486.sh's rules).
# Undo, on the box: rm -rf /mnt/raid/smarton/fasth3-dev1452/{tasks/t1526,out/t1526,tree-4c8f8bd1563f}
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=$P/t1526
A=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452
SHA=4c8f8bd1563f43a701639882bf735feb6bad7819; BUILD=74d30a3909cd40dedd637b3e458001c13a5e30f0
G=$P/worktrees/t1526-land; L=/home/smarton/fasth3/data/t1526/tree-${SHA:0:12}
TTP=$P/harness/bin/ttp; CPU=$P/harness/bin/fasth3-cpu
SSH="$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
SIDE="models tests tt_py_test_utils_common conftest.py pytest.ini"
cd $R || exit 1
# wait while the minute ends in 7, 8 or 9, or a call of $1 seconds would run into such a minute
gap() {
  local m s
  while m=$(date +%M); s=$(date +%S); case $m in ?7|?8|?9) true ;; *) [ $(( (10#$m % 10) * 60 + 10#$s + $1 )) -gt 418 ] ;; esac; do sleep 15; done
}
box() {  # box SECONDS 'command for the box'
  gap $(($1 + 35))
  $TTP lock --shared --timeout 30 $A -- timeout $1 $SSH $A "$2" < /dev/null
}
put() {  # put MOST-SECONDS RSYNC-OPTIONS-AND-SOURCES... DEST-ON-THE-BOX (the limit is cut to what is left)
  local n=$1 left; shift
  gap 70
  left=$(( 418 - (10#$(date +%M) % 10) * 60 - 10#$(date +%S) - 35 )); [ $left -lt $n ] && n=$left
  $CPU $TTP lock --shared --timeout 30 $A -- timeout $n rsync -a --partial -e "$SSH" "${@:1:$#-1}" "$A:${!#}" < /dev/null
}
HEAD="T=$T; K=\$T/tasks/t1526; W=\$T/tree-${SHA:0:12}; cd \$T || exit 9; "
case ${1:?ship or status} in
ship)
  # the 17 files that differ between the build and the head, with the head's sha256 (read from git, no checkout)
  [ "$(cat $L/COMMIT 2> /dev/null)" = $SHA ] || { echo "ship: $L is not the head's tree (t1526/mktree1526.sh makes it)"; exit 1; }
  $CPU bash -c "set -o pipefail; git -C $G diff --name-only $BUILD $SHA -- $SIDE | while read -r f; do printf '%s  %s\n' \"\$(git -C $G show $SHA:\$f | sha256sum | cut -c1-64)\" \"\$f\"; done > $D/head.sha256.new" \
    && [ -s $D/head.sha256.new ] || { echo "ship: the list of the head's files was not made"; exit 1; }
  mv $D/head.sha256.new $D/head.sha256
  [ -z "$(git -C $G diff --name-only $BUILD $SHA -- . $(printf ':!%s ' $SIDE))" ] || { echo "ship: the head differs from the build outside the Python side: this box's build does not fit"; exit 1; }
  $CPU bash -c "cd $L && sha256sum -c --quiet $D/head.sha256" || { echo "ship: $L does not hold the head's files"; exit 1; }
  NG=$(git -C $G ls-tree -r --name-only $SHA -- $SIDE | wc -l)
  NL=$(cd $L && find $SIDE -type f -o -type l | grep -vc -e /__pycache__/ -e /drive_t1205_)
  [ "$NG" = "$NL" ] || { echo "ship: $L holds $NL files, the head $NG"; exit 1; }
  echo "ship: $(wc -l < $D/head.sha256) files differ from the build; the tree holds $NG files"
  put 60 $D/arm1526d.sh $D/d-off-mo.sh $D/d-on-mo.sh $D/d-off-sc1.sh $D/d-on-sc1.sh $D/d-ld-mo.sh $D/d-ld-sc1.sh \
    $D/telem1526d.py $P/t1486/telem1500.py $D/drive_flash1526.py $D/cases1526.json $D/head.sha256 $T/tasks/t1526/ \
    || { echo "ship: scripts not sent (rc $?)"; exit 1; }
  echo "ship: scripts sent"
  put 280 -c --copy-dest=$T/tt-metal-${BUILD:0:12} --exclude=/COMMIT --exclude='drive_t1205_*' --exclude=__pycache__ \
    $L/ $T/tree-${SHA:0:12}/ || { echo "ship: tree not all sent yet (rc $?); run ship again, it goes on"; exit 1; }
  echo "ship: tree sent"
  box 40 "$HEAD"'n=$(cd $W && find '"$SIDE"' -type f -o -type l | grep -vc -e /__pycache__/ -e /drive_t1205_)
    [ "$n" = '"$NG"' ] || { echo "TREE1526 bad: $n files, not '"$NG"'"; exit 8; }
    (cd $W && sha256sum -c --quiet $K/head.sha256) || { echo "TREE1526 bad: the head files differ"; exit 8; }
    echo '"$SHA"' > $W/COMMIT && echo "TREE1526 ok: $n files, COMMIT $(cat $W/COMMIT)"' || { echo "ship: the box's tree is not proven (rc $?)"; exit 1; }
  echo "ship: sent" ;;
status)
  box 60 "$HEAD"'echo "ON THE BOX"; du -sh $K $W $T/out/t1526 2>&1 | tr "\n" ";"; echo; ls -la $K 2>&1 | tail -n +2 | cut -c1-120
    echo "DISK $(df -h --output=avail,pcent $T | tail -1)"
    echo "LEAVES"; ls -d $T/cache/dit/minimax-h3/transformer_resident_adaln_flash_*/* $T/cache/dit/minimax-h3/text_encoder/* $T/cache/dit/minimax-h3/vae_decoder*/* $T/cache/dit/minimax-h3/audio_decoder*/* 2>&1 | sed "s|$T/cache/dit/minimax-h3/||" | head -30
    echo "CHECKS"; for a in off-mo on-mo off-sc1 on-sc1 ld-mo ld-sc1; do bash $K/arm1526d.sh $a check 2>&1 | tail -n 2 | cut -c1-600; echo "CHECK1526 $a rc ${PIPESTATUS[0]}"; done
    echo "PLUGIN $(env -i PATH=$T/venv/bin:/usr/bin:/bin PYTHONPATH=$K PYTHONDONTWRITEBYTECODE=1 $T/venv/bin/python -c "import telem1526d; print(1)" 2>&1 | tail -n 1 | cut -c1-120) (1: the telemetry plugin imports); syntax $(bash -n $K/arm1526d.sh 2>&1 | wc -l) (0: ok); load $(cut -d" " -f1-3 /proc/loadavg)"
    echo "LANE"; ls -t $T/jobs/_run 2> /dev/null | head -5 | tr "\n" " "; echo
    ps -eo pid,etimes,args 2> /dev/null | grep -E "job1467|port1486|arm1526d|pytest" | grep -v grep | cut -c1-160 | head -8' ;;
*) echo "ship or status"; exit 2 ;;
esac
