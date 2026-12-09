#!/bin/bash
# t1612, blx04 side: what a task-1612 job needs on yyz2-c21u08, sent and checked: the Python tree and the build of
# ltx-rt a29b7b89691c, the driver drive1612.py, job1612.sh and three env files. CPU and disk only: no device, no lock,
# no sudo. Every step can be run again. Nothing outside $T is written on the box and nothing there is deleted (the old
# build and tree stay as they are). Pattern: tt-project/t1593/stage1593.sh.
# Usage: stage1612.sh     (prints STAGE_OK at the end; the box then has $T/DONE-stage1612)
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
SHA=a29b7b89691c78f625dd18c3b71074ef6ae9e077; K=${SHA:0:12}
S=/home/smarton/fasth3/data/t1612/stage; B0=/home/smarton/fasth3/data/builds/$K
BOX=${BOX1612:-yyz2-c21u08}; T=${T1612:-/mnt/raid/smarton/fasth3-c21u08}  # the lane: yyz2-c21u08, or yyz2-d30u08 by these two
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "stage1612 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }

# 1. the build on blx04 ended well and is the commit's
[ -e $B0/.fh-build-ok ] || { say "no finished build: $B0/.fh-build-ok is missing"; exit 1; }
[ -s $B0/ttnn/ttnn/_ttnn.so ] || { say "the build $B0 has no ttnn/ttnn/_ttnn.so"; exit 1; }
[ "$(git -C $B0 rev-parse HEAD)" = $SHA ] || { say "the build $B0 is not at $SHA"; exit 1; }

# 2. the tree: the commit's Python files, staged here, then sent (COMMIT goes last: a tree with COMMIT is whole)
W=$S/tree-$K
mkdir -p $S/in $S/bin $S/tasks
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $SHA > $W.new/COMMIT; mv $W.new $W
fi
HAVE=$($SSH $BOX "cat $T/tree-$K/COMMIT 2> /dev/null || true")
if [ "$HAVE" = $SHA ]; then
  say "tree: $T/tree-$K is on the box already"
else
  "${RS[@]}" --exclude=/tree-$K/COMMIT $W $BOX:$T/
  "${RS[@]}" $W/COMMIT $BOX:$T/tree-$K/
  [ "$($SSH $BOX "cat $T/tree-$K/COMMIT")" = $SHA ] || { say "tree: COMMIT on the box is not $SHA"; exit 1; }
  say "tree: sent"
fi

# 3. the build. Task 1593's tip chain puts the same build in the same folder (marker DONE-build-$K: copied from
# blx04, or compiled on the box by build1593.sh under jobs/build-$K/lock). A build compiled on the box is never
# written over and a running compile is never written into; a copy of blx04's build is the same files, sent again.
HOW=$($SSH $BOX "if [ -e $T/jobs/build-$K/lock ] && ! flock -n $T/jobs/build-$K/lock true; then echo compiling; \
  elif grep -qs 'compiled on' $T/DONE-build-$K; then echo compiled; \
  elif [ -e $T/DONE-build-$K ] && [ -s $T/build-$K/ttnn/ttnn/_ttnn.so ]; then echo present; else echo copy; fi")
case $HOW in
compiling) say "build: a compile runs in $T/build-$K on the box (task 1593); nothing sent, run this again when it has ended"; exit 1 ;;
compiled) say "build: $T/build-$K was compiled on the box (DONE-build-$K); it is kept as it is" ;;
present)  # another task's finished copy of blx04's build (task 1588 on yyz2-d30u08): never sent or built a second time
  [ "$($SSH $BOX "sha256sum < $T/build-$K/ttnn/ttnn/_ttnn.so")" = "$(sha256sum < $B0/ttnn/ttnn/_ttnn.so)" ] \
    || { say "build: $T/build-$K is there (DONE-build-$K) but its _ttnn.so is not blx04's; nothing written"; exit 1; }
  say "build: $T/build-$K is there with DONE-build-$K and blx04's _ttnn.so; it is kept as it is"
  ;;
copy)
  # the receiver at best-effort io, not idle class; CMake's object folders stay on blx04 (stage1593.sh's options)
  nice -n 19 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $B0/ $BOX:$T/build-$K/
  say "build: sent"
  ;;
*) say "build: the box did not answer ($HOW)"; exit 1 ;;
esac
$SSH $BOX "cd $T/build-$K && test -s ttnn/ttnn/_ttnn.so && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1"

# 4. the small files: written here first, sent to $T/tmp/stage1612, checked there, then renamed into place
cp $P/t1612/drive1612.py $S/in/drive1612.py
cp $P/t1612/job1612.sh $S/bin/job1612.sh; chmod +x $S/bin/job1612.sh
grep -q '# READY1205' $S/in/drive1612.py && bash -n $S/bin/job1612.sh
echo T1488_LADDER=75776 > $S/tasks/t1612-flash.env
echo T1205_FIRST=hyperflow > $S/tasks/t1612-hf.env
printf '%s\n' T1205_FIRST=hyperflow T1588_BUILD=1 > $S/tasks/t1612-hfbuild.env
# both plans of chain1612.sh, one per line: the check below reads them with the driver's own parser
sed -n 's/^PLAN_FLASH=//p; s/^PLAN_HF=//p' $P/t1612/chain1612.sh > $S/in/plans1612.txt
[ "$(grep -c . $S/in/plans1612.txt)" = 2 ] || { say "chain1612.sh does not have its two plans"; exit 1; }
cat > $S/bin/imp1612.py <<'EOF'
# t1612: the imports a job1612.sh job makes, with no device opened (after tt-project/t1452/imp1452.py), what
# drive1612.py takes hold of in the tree, and both plans read by the staged driver. Needs W (tree), B (build),
# DRV (the driver) and PLANS (a file, one plan per line) in the environment.
import importlib.util, os, sys
sys.path[:0] = [os.environ["W"], os.environ["B"] + "/ttnn", os.environ["B"] + "/tools"]
import torch, ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
import models.tt_dit.tests.models.minimax_h3.common_av as cav
from models.tt_dit.utils import cache, video
assert os.path.realpath(ttnn.__file__).startswith(os.path.realpath(os.environ["B"]) + "/"), ttnn.__file__
for cls in (MiniMaxH3FlashPipeline, pt.MiniMaxH3TurboPipeline):
    for name in ("_request_ladder", "_select_bucket", "_decode_video"):
        assert callable(getattr(cls, name, None)), f"{cls.__name__} has no {name}"
assert 76800 in pm.MINIMAX_H3_BUCKET_LADDER_4X8 and 6 in FLASH_SIGMA_GRIDS, "the ladder or the 6-forward grid changed"
os.environ.update(T1205_ROOT=os.environ["TMPDIR"] + "/check1612/root", T1205_DEADLINE="0", T1205_LABEL="check",
                  T1205_FRAME="none", T1205_PLAN="", MINIMAX_H3_FLASH_PATH="none")
spec = importlib.util.spec_from_file_location("drive1612", os.environ["DRV"])
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)
counts = []
for line in open(os.environ["PLANS"]).read().split():
    drv.PLAN = [x for x in line.split(",") if x]
    todo = drv._plan()
    assert len({c["name"] for c in todo}) == len(todo), "a clip is in the plan twice"
    counts.append(f"{len(todo)} clips, arms {''.join(sorted({c['arm'] for c in todo}))}")
assert len(counts) == 2, counts
print("IMPORT_OK torch", torch.__version__, "ttnn", os.path.dirname(ttnn.__file__), "grids", sorted(FLASH_SIGMA_GRIDS)[:6],
      "plans:", "; ".join(counts))
EOF
FILES="in/drive1612.py in/plans1612.txt bin/job1612.sh bin/imp1612.py tasks/t1612-flash.env tasks/t1612-hf.env tasks/t1612-hfbuild.env"
(cd $S && sha256sum $FILES > SHA256SUMS.t1612)
$SSH $BOX "mkdir -p $T/tmp/stage1612 $T/in $T/bin $T/tasks $T/home"
(cd $S && "${RS[@]}" -R $FILES SHA256SUMS.t1612 $BOX:$T/tmp/stage1612/)
# the marker of an earlier run goes first: it stands for the files that were checked then
$SSH $BOX "cd $T/tmp/stage1612 && sha256sum -c --quiet SHA256SUMS.t1612 && bash -n bin/job1612.sh && chmod +x bin/job1612.sh \
  && rm -f $T/DONE-stage1612 \
  && for f in $FILES; do cp -p \$f $T/\$f.new1612 && mv -f $T/\$f.new1612 $T/\$f || exit 1; done && echo SMALL_OK"
say "small files: in place"

# 5. the import check of this build with this tree: CPU only, the chips hidden (as box1593.sh check, on CPUs 8-15)
B=$T/build-$K; WB=$T/tree-$K; C=$T/tmp/check1612
$SSH -o ServerAliveInterval=30 $BOX "mkdir -p $C/jit && cd $C && \
  nice -n 19 ionice -c3 taskset -c 8-15 env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp \
  LANG=C.UTF-8 TT_VISIBLE_DEVICES= W=$WB B=$B DRV=$T/in/drive1612.py PLANS=$T/in/plans1612.txt \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$WB PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  TT_METAL_CACHE=$C/jit T1205_CASES=$T/in/cases.json $T/venv/bin/python -I -B $T/bin/imp1612.py > $C/imp.log 2>&1; rc=\$?; \
  if [ \$rc = 0 ] && grep -aq IMPORT_OK $C/imp.log; then grep -a IMPORT_OK $C/imp.log | cut -c1-300; touch $T/DONE-stage1612; \
  else echo import check rc \$rc; tail -n 12 $C/imp.log | cut -c1-240; exit 1; fi" || { say "the import check failed: no DONE-stage1612"; exit 1; }
say "import check passed, DONE-stage1612 is set"
echo STAGE_OK
