#!/bin/bash
# t1637, blx04 side: what a task-1637 job needs on a lane, sent and checked: the Python tree of ltx-rt e6b750851e27
# (the build a29b7b89691c serves it: no change in ttnn or tt_metal; the method of t1588/stage1588.sh `tree`), the
# driver drive1637.py, prof1637.py, job1637.sh and the env files of the profile mode. CPU and disk only: no device,
# no lock, no sudo. Every step can be run again. On a lane only our own files are written, by rsync, inside the lane
# folder; the other ssh calls only read. Nothing there is deleted.
# Usage: stage1637.sh [check] [<lane> ...]     (no lane named: yyz2-d30u08 and yyz2-c21u08, the lanes job1637.sh knows)
#   prints STAGE_OK <lane> for each lane done; the lane then has DONE-stage1637 (the sha256 list of the small files)
#   check: also the import check on blx04 (the staged driver and its profile hooks against the staged tree and
#   blx04's build, the chain's plans read by the driver's own parser; chips hidden, through fasth3-cpu)
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
SHA=e6b750851e27156b6c89be39e656ac9ce9fbc54c; C12=${SHA:0:12}; K=a29b7b89691c
S=/home/smarton/fasth3/data/t1637/stage; BK=/home/smarton/fasth3/data/builds/$K
LANES=$P/harness/bin/fasth3-lanes.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "stage1637 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
CHECK=0; if [ "${1:-}" = check ]; then CHECK=1; shift; fi

# 1. the build on blx04 ended well and serves the commit
[ -e $BK/.fh-build-ok ] || { say "no finished build: $BK/.fh-build-ok is missing"; exit 1; }
git -C $BK diff --quiet $SHA -- ttnn tt_metal || { say "$C12 changes ttnn or tt_metal against the build $K: it needs its own build"; exit 1; }

# 2. the tree, staged here: the commit's Python files, BUILD = the build's key, COMMIT last (a tree with COMMIT is whole)
W=$S/tree-$C12
mkdir -p $S/in $S/bin $S/tasks
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $K > $W.new/BUILD
  echo $SHA > $W.new/COMMIT; mv $W.new $W
fi

# 3. the small files, staged here and checked
cp $P/t1637/drive1637.py $S/in/drive1637.py
cp $P/t1637/prof1637.py $S/in/prof1637.py
cp $P/t1637/job1637.sh $S/bin/job1637.sh; chmod 755 $S/bin/job1637.sh
grep -q '# READY1205' $S/in/drive1637.py && bash -n $S/bin/job1637.sh
echo T1637_PROFILE=1 > $S/tasks/t1637-prof.env                     # a profile job: 32 MiB FIFOs, the CSV at mesh close
printf '%s\n' T1637_PROFILE=1 T1637_PRIME=1 > $S/tasks/t1637-prime.env  # a prime job by order: compile only, no CSV
FILES="in/drive1637.py in/prof1637.py bin/job1637.sh tasks/t1637-prof.env tasks/t1637-prime.env"
(cd $S && sha256sum $FILES > SHA256SUMS.t1637)

# 4. (check) the import check on blx04: no device is opened, the chips are hidden
if [ $CHECK = 1 ]; then
  sed -n 's/^PLAN_U=//p; s/^PLAN_T=//p; s/^PLAN_E=//p' $P/t1637/chain1637.sh > $S/plans1637.txt
  [ "$(grep -c . $S/plans1637.txt)" = 3 ] || { say "chain1637.sh does not have its three plans"; exit 1; }
  cat > $S/imp1637.py <<'EOF'
# t1637: the imports a job1637.sh job makes, with no device opened, the profile hooks of prof1637.py put in by the
# staged driver, and the chain's plans read by the driver's own parser. Needs W (tree), B (build), DRV, PROF, PLANS.
import importlib.util, inspect, os, sys
sys.path[:0] = [os.environ["W"], os.environ["B"] + "/ttnn", os.environ["B"] + "/tools"]
import torch, ttnn
from models.tt_dit.layers.module import Module
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from ttnn import decorators
assert os.path.realpath(ttnn.__file__).startswith(os.path.realpath(os.environ["B"]) + "/"), ttnn.__file__
for name in ("_request_ladder", "_select_bucket", "_decode_video"):
    assert callable(getattr(MiniMaxH3FlashPipeline, name, None)), f"MiniMaxH3FlashPipeline has no {name}"
assert 6 in FLASH_SIGMA_GRIDS, "the 6-forward grid changed"
key = ("t2va", 4, 8)  # Flash's own rungs on the 4x8 mesh: 73728 for the 10 s text request, 77824 for first + last
assert 73728 in pf.FLASH_TEXT_RUNGS[key], f"Flash's text rungs changed: {pf.FLASH_TEXT_RUNGS}"
assert 77824 in pf.FLASH_TABLE_FLOOR_RUNGS[key], f"Flash's first + last rungs changed: {pf.FLASH_TABLE_FLOOR_RUNGS}"
assert '"audio"' in inspect.getsource(pm), "the pipeline has no section named audio (T1637_PROF_STOP)"
assert callable(ttnn._ttnn.get_device_operation_id)
os.environ.update(T1205_ROOT=os.environ["TMPDIR"] + "/root", T1205_DEADLINE="0", T1205_LABEL="check", T1205_FRAME="none",
                  T1205_PLAN="", MINIMAX_H3_FLASH_PATH="none", T1637_PROF=os.environ["PROF"])
spec = importlib.util.spec_from_file_location("drive1637", os.environ["DRV"])
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)
assert drv.PROF is not None and drv.PROF_STOP == "audio", "the driver did not load prof1637.py"
assert Module.__call__.__name__ == "module_call", "the module hook is not in"
assert decorators.FastOperation.__call__.__name__ == "op_call" and decorators.Operation.__call__.__name__ == "op_call"
counts = []
for line in open(os.environ["PLANS"]).read().split():
    drv.PLAN = [x for x in line.split(",") if x]
    todo = drv._plan()
    assert len({c["name"] for c in todo}) == len(todo), "a clip is in the plan twice"
    assert all(c["model"] == "flash" and c["frames"] == 243 and c["forwards"] == 6 for c in todo), "not a 10 s Flash plan"
    counts.append(f"{len(todo)} clips ({sum(c['warm'] for c in todo)} warm-ups)")
assert len(counts) == 3, counts
print("IMPORT_OK torch", torch.__version__, "ttnn", os.path.dirname(ttnn.__file__), "op id", drv.PROF.ops(), "plans:", "; ".join(counts))
EOF
  C=$S/check; mkdir -p $C/jit $C/tmp $C/home
  (cd $C && $P/harness/bin/fasth3-cpu env -i PATH=$G/python_env/bin:/usr/local/bin:/usr/bin:/bin HOME=$C/home TMPDIR=$C/tmp \
    LANG=C.UTF-8 TT_VISIBLE_DEVICES= W=$W B=$BK DRV=$S/in/drive1637.py PROF=$S/in/prof1637.py PLANS=$S/plans1637.txt \
    LD_LIBRARY_PATH=$BK/build_Release/lib TT_METAL_HOME=$BK TT_METAL_KERNEL_PATH=$W PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    TT_METAL_CACHE=$C/jit T1205_CASES=$P/t1526/cases1526.json $G/python_env/bin/python -I -B $S/imp1637.py > $C/imp.log 2>&1) \
    || { say "the import check failed:"; tail -n 12 $C/imp.log | cut -c1-240; exit 1; }
  grep -a IMPORT_OK $C/imp.log | cut -c1-300
fi

# 5. each lane: one read, the tree if it is not there, the small files, the marker last, one read to verify
if [ $# = 0 ]; then set -- yyz2-d30u08 yyz2-c21u08; fi
for BOX in "$@"; do
  T=$(grep "^$BOX " $LANES | cut -d' ' -f3)
  case $BOX:$T in yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08|yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08) ;; *) say "$BOX is not a lane job1637.sh knows (or its line in $LANES changed)"; exit 2 ;; esac
  HAVE=$($SSH $BOX "cat $T/tree-$C12/COMMIT $T/tree-$C12/BUILD 2> /dev/null | tr '\n' ' '; test -s $T/build-$K/ttnn/ttnn/_ttnn.so && test -e $T/DONE-build-$K && echo build-ok")
  case $HAVE in *build-ok) ;; *) say "$BOX: no finished build $T/build-$K with DONE-build-$K ($HAVE); nothing sent"; exit 1 ;; esac
  if [ "$HAVE" = "$SHA $K build-ok" ]; then
    say "$BOX tree: $T/tree-$C12 is there already (COMMIT and BUILD as staged)"
  else
    "${RS[@]}" --exclude=/tree-$C12/COMMIT $W $BOX:$T/
    "${RS[@]}" $W/COMMIT $BOX:$T/tree-$C12/
    say "$BOX tree: sent"
  fi
  (cd $S && "${RS[@]}" -R $FILES $BOX:$T/)
  "${RS[@]}" $S/SHA256SUMS.t1637 $BOX:$T/DONE-stage1637
  $SSH $BOX "cd $T && sha256sum -c --quiet DONE-stage1637 && bash -n bin/job1637.sh && test -x bin/job1637.sh \
    && test \"\$(cat tree-$C12/COMMIT)\" = $SHA && test \"\$(cat tree-$C12/BUILD)\" = $K \
    && test -d tree-$C12/models/tt_dit/tests/models/minimax_h3 && test -s build-$K/ttnn/ttnn/_ttnn.so \
    && test -s in/cases.json && test -s in/frames/ex4-first.png && test -s in/frames/ex4-last.png \
    && echo \"VERIFY_OK \$(hostname -s): \$(ls -l in/drive1637.py in/prof1637.py bin/job1637.sh tasks/t1637-prof.env tasks/t1637-prime.env | tr -s ' ' | cut -d' ' -f5,9 | tr '\n' ' ') tree-$C12 \$(cat tree-$C12/BUILD) \$(find tree-$C12 -type f | wc -l) files\"" \
    || { say "$BOX: the verify read failed"; exit 1; }
  echo "STAGE_OK $BOX"
done
