#!/bin/bash
# t1599, blx04 side: stages FastH3's lane on f302 (om-f3-gbh02, a TYO2 serving box). CPU and disk only: it opens no
# device and submits nothing. It writes only inside the lane folder sulphur named in its answer to our note (question a):
# that folder's path is the one line of tt-project/t1599/LANE, written by hand from the answer. No LANE file, no write.
# Run each mode under the box lock, e.g. `ttp detach stage-build --lock om-f3-gbh02 -- tt-project/t1599/stage1599.sh build`,
# and record it in the ledger in the same run: `ttp machines change add om-f3-gbh02 "<what and why>" --undo "<cmd>" ...`.
# Usage: stage1599.sh prep (blx04 only, needs no LANE) | lane | small | build | tree <commit> | box <box1599.sh arguments> | weights-fetch | more-fetch
#        | adapters | route <broker|yield> <hold check words, or guard>
# Weights sulphur lets us read in place: `stage1599.sh box link flash /mnt/sulphur/...`, then `stage1599.sh box sha ...`.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1599/stage; SHA=ba296b215de653fbed0076d0a75e3e1915e176db
B0=/home/smarton/fasth3/data/builds/f1d42f712847
BOX=om-f3-gbh02; H3=/home/smarton/models/minimax-h3
driver() {  # the driver at the commit of task 1598's proven stop path (tt-project/t1599/STOPPATH, written by open1599.sh)
  local c; c=$(cut -d' ' -f1 $P/t1599/STOPPATH 2> /dev/null || true)
  case $c in ''|*[!0-9a-f]*) echo "stage1599: no STOPPATH commit (task 1598's stop path is not proven yet): no driver is staged"; exit 2 ;; esac
  mkdir -p $S/in
  git -C $G show $c:tt-project/t1598/drive_flash1598.py > $S/in/drive_flash.py.new
  grep -q T1205_STOP_FILE $S/in/drive_flash.py.new
  grep -q '# READY1205' $S/in/drive_flash.py.new
  grep -q '_stop_gate' $S/in/drive_flash.py.new   # the gate that reads the stop file before the device open (job1599.sh refuses a driver without it)
  python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' $S/in/drive_flash.py.new
  mv $S/in/drive_flash.py.new $S/in/drive_flash.py
}
prep_small() {  # the small stage on blx04's disk only (no ssh, no LANE needed): the tip's tree, driver, lists, scripts
  mkdir -p $S/in/frames $S/bin $S/tasks
  W=$S/tree-${SHA:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $SHA > $W.new/COMMIT; mv $W.new $W
  fi
  git -C $B0 diff --quiet $SHA -- ttnn tt_metal   # the build's sources are the tip's
  driver   # t1593's driver (t1526's plus the leaf writer) plus task 1598's stop path; nothing in its code names a box
  echo T1588_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1599/box1599.sh $P/t1599/job1599.sh $P/t1599/submit1599.sh $S/bin/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
}
if [ "${1:-}" = prep ]; then prep_small; echo "PREP_OK $S $(du -sh $S | cut -f1)"; exit 0; fi
[ -s $P/t1599/LANE ] || { echo "stage1599: no tt-project/t1599/LANE (the folder from sulphur's answer): nothing is written on f302"; exit 75; }
T=$(head -n 1 $P/t1599/LANE)
case $T in /*) ;; *) echo "stage1599: LANE must be an absolute path"; exit 2 ;; esac
case $T in *..*|*[!A-Za-z0-9_./-]*|/|/mnt|/mnt/sulphur|/home|/home/ubuntu) echo "stage1599: LANE $T is not a folder of our own"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1599.sh"
case ${1:?lane, small, build, tree, box, weights-fetch, more-fetch, adapters or route} in
lane)
  # the folder itself: made only when it does not exist yet or is already ours (its LANE file names it)
  $SSH $BOX "set -e; [ \"\$(hostname -s)\" = OM-F3-GBH02 ]
    if [ -e $T ] && [ ! -e $T/LANE ] && [ -n \"\$(ls -A $T 2> /dev/null | head -n 1)\" ]; then echo 'lane: $T exists, is not empty and is not ours'; exit 3; fi
    mkdir -p $T && echo $T > $T/LANE && df -h --output=avail $T | tail -n 1 && echo LANE_OK $T"
  ;;
small)
  prep_small
  $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ]"
  "${RS[@]}" $S/in $S/bin $S/tasks $S/tree-${SHA:0:12} $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && cat tree-${SHA:0:12}/COMMIT && touch DONE-small"
  ;;
tree)
  # another commit's Python tree beside the tip's: only when the build serves it
  C=$(git -C $G rev-parse --verify "${2:?commit}^{commit}"); W=$S/tree-${C:0:12}
  git -C $B0 diff --quiet $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the build f1d42f712847: it needs its own build"; exit 3; }
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  "${RS[@]}" $W $BOX:$T/
  $SSH $BOX "cat $T/tree-${C:0:12}/COMMIT"
  ;;
build)
  # blx04's build of the tip, copied (no compile on the box); CMake's object folders stay on blx04. Low priority on
  # both ends: the box serves users.
  $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ]"
  nice -n 19 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $B0/ $BOX:$T/build-f1d42f712847/
  $SSH $BOX "cd $T/build-f1d42f712847 && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1 && touch $T/DONE-build"
  ;;
box)
  shift; $X "$@"   # venv, check, link ..., fetch ..., sha ...: all CPU and disk, inside the lane folder
  ;;
weights-fetch)
  # only where sulphur's copies may not be linked: Flash and the base parts a Flash clip loads, from public Hugging Face
  $X fetch flash; $X sha SHA256SUMS.flash models/flash flash
  $X fetch base
  "${RS[@]}" $H3/model_index.json $H3/modular_model_index.json $BOX:$T/models/minimax-h3/
  $X sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base
  ;;
more-fetch)
  $X fetch transformer; $X sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer @transformer
  ;;
adapters)
  # the two step adapters, from blx04 (0.9 G), where sulphur's folder has no copy with the same sha256
  $SSH $BOX "mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $X sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
cache)
  # Our own Flash transformer leaf (36 G; written by our blx04 jobs 623 and 632, its manifest carries no content key and
  # its folder name the Flash file's digest), copied so the box need not convert it in device jobs that each push the
  # serving worker out. Never sulphur's cache (its answer b): a leaf that is a link on blx04 (text encoder, audio
  # decoder, vision tower: they point into sulphur's cache there) is refused here and is built on the box by the job.
  LEAF=transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9/TP4_0_SP8_1_mesh4x8_bf16
  SRC=/home/smarton/fasth3/data/t1444/dit_cache/minimax-h3/$LEAF; DP=$T/cache/dit/minimax-h3/${LEAF%/*}; DN=${LEAF##*/}
  [ -d $SRC ] && [ ! -L $SRC ] && [ ! -L ${SRC%/*} ] && [ -z "$(find $SRC -type l | head -n 1)" ] || { echo "cache: $SRC is not a real folder of our own"; exit 3; }
  [ "$(stat -c %U $SRC)" = smarton ] || { echo "cache: $SRC is not ours"; exit 3; }
  n=$(find $SRC -type f | wc -l); b=$(find $SRC -type f -printf '%s\n' | awk '{s += $1} END {print s}')
  $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ] && mkdir -p $DP && if [ -e $DP/$DN ]; then echo 'CACHE_THERE $DP/$DN'; exit 9; fi" || { r=$?; [ $r = 9 ] && exit 0; exit $r; }
  # One ssh stream from blx04 to this box carries about 2 MB/s (measured 03:23 EST 12-09), so the leaf goes in 8 streams,
  # each at most 6 MB/s: under 50 MB/s together, the box serves users over the same line. A second run goes on where the
  # first stopped (files already whole are skipped).
  find $SRC -type f -printf '%s %P\n' | sort -rn | cut -d' ' -f2- > $S/cache.files
  rm -f $S/cache.part.*; split -n r/8 -d $S/cache.files $S/cache.part.
  # Each stream is a connection of its own (ControlPath=none): through the harness's one shared ssh connection to the
  # box 8 streams still got 2 MB/s together and used up its sessions (03:27 EST). On connections of their own they got
  # 2.5 MB/s together: the line is the limit, not the stream count. Run 6116 dropped this copy (36 G = 4 h) and lets the
  # job build the leaf on the box (tasks/build.env). Do not run this mode once a job has started to build the leaf.
  pids=(); for f in $S/cache.part.*; do
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH -o ControlPath=none -o ControlMaster=no" \
      --bwlimit=6000 --files-from=$f $SRC/ $BOX:$DP/.copy-$DN/ & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
  [ $rc = 0 ] || { echo "cache: a stream ended rc $rc; run it again, it goes on where it stopped"; exit $rc; }
  $SSH $BOX "cd $DP && [ \"\$(find .copy-$DN -type f | wc -l)\" = $n ] && [ \"\$(find .copy-$DN -type f -printf '%s\n' | awk '{s += \$1} END {print s}')\" = $b ] \
    && mv .copy-$DN $DN && touch $T/DONE-cache-flash && echo \"CACHE_OK $DP/$DN: $n files, $b bytes\""
  ;;
route)
  # the entry route and the stream-hold check, exactly as sulphur's answer to question (c) names them
  R=${2:?broker or yield}; shift 2; H="$*"
  case $R in broker|yield) ;; *) echo "route: broker or yield"; exit 2 ;; esac
  [ -n "$H" ] || { echo "route: the hold check sulphur named (or guard, with yield)"; exit 2; }
  case $H in *[!A-Za-z0-9_./\ =:,-]*) echo "route: the hold check has a character this script does not pass on"; exit 2 ;; esac
  # READY_URL (optional): the serving edge's own /health; the gate then also wants device_ready and worker_up true
  U=${READY_URL:-}; case $U in ''|http://127.0.0.1:*/health) ;; *) echo "route: READY_URL is the box's own /health URL"; exit 2 ;; esac
  { printf 'route=%s\nhold=%s\n' "$R" "$H"; [ -z "$U" ] || printf 'ready=%s\n' "$U"; } | $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ] && cat > $T/ROUTE.new && mv $T/ROUTE.new $T/ROUTE && cat $T/ROUTE"
  ;;
wrapper)
  # the submit wrapper alone, after a change to its gate: a temporary name beside it, then renamed over it
  bash -n $P/t1599/submit1599.sh
  $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ]"
  scp -q -o BatchMode=yes -o ConnectTimeout=15 $P/t1599/submit1599.sh $BOX:$T/bin/submit1599.sh.new
  $SSH $BOX "cd $T/bin && bash -n submit1599.sh.new && chmod +x submit1599.sh.new && mv submit1599.sh.new submit1599.sh && sha256sum submit1599.sh | cut -c1-16"
  sha256sum $P/t1599/submit1599.sh | cut -c1-16
  ;;
body)
  # the job body and the driver alone, after the stop-path fix (job 526 on f202): temporary names beside them, then
  # renamed over them. No job of ours runs on the box then: the lane's HOLD file is shut until open1599.sh open.
  driver
  bash -n $P/t1599/job1599.sh
  grep -q 'T1205_STOP_FILE=\$STOPF' $P/t1599/job1599.sh
  if grep -qE 'kill -(KILL|9)|timeout -s' $P/t1599/job1599.sh; then echo "body: job1599.sh still has a SIGKILL or a timeout(1)"; exit 3; fi
  $SSH $BOX "[ \"\$(cat $T/LANE)\" = $T ]"
  scp -q -o BatchMode=yes -o ConnectTimeout=15 $P/t1599/job1599.sh $BOX:$T/bin/job1599.sh.new
  scp -q -o BatchMode=yes -o ConnectTimeout=15 $S/in/drive_flash.py $BOX:$T/in/drive_flash.py.new
  a=$($SSH $BOX "cd $T && bash -n bin/job1599.sh.new && chmod +x bin/job1599.sh.new && mv bin/job1599.sh.new bin/job1599.sh && mv in/drive_flash.py.new in/drive_flash.py && sha256sum bin/job1599.sh in/drive_flash.py | cut -c1-16 | tr '\n' ' '")
  b=$(sha256sum $P/t1599/job1599.sh $S/in/drive_flash.py | cut -c1-16 | tr '\n' ' ')
  [ "$a" = "$b" ] || { echo "body: the box's copies differ from ours: $a / $b"; exit 3; }
  echo "BODY_OK $(cut -d' ' -f1 $P/t1599/STOPPATH) $b"
  ;;
*) echo "lane, small, build, tree, box, weights-fetch, more-fetch, adapters, cache, route, wrapper or body"; exit 2 ;;
esac
