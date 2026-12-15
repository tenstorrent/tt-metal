#!/bin/bash
# t1891: the device check of the landed head, through chainh.sh (the kit's send.sh run), after the landing.
# 1. stages the landed head's Python tree on yyz2-d30u08 as t1891/tree-<sha12>: a hard-link copy of the proof tree
#    tree-07f7fdc43340 plus what `git archive` of the head has under models/tt_dit (rsync replaces a changed file by
#    rename, so the other trees keep theirs); refuses a head that changes the tree outside models/tt_dit or a build
#    input other than the ones of build key <build key>.
# 2. sends p0 (the kernel cache job: split off, one clip; p0b if it ended before its clip), then p1: the 18-clip
#    sequence with the split on by its key, serving's line fabric set. Stops at the first job that is not clean.
# Kernel sources stay tree-c1386094baad (the kernel cache is keyed by that path). Task 1908's jobs go first (o939).
# usage: chainpost.sh <landed commit> <build key> [<git dir with the commit>]
# CHAINPOST_SKIP="p1": a tag that is not read and not sent, so the job goes as its next name (p1r2). p1 (job 377)
# ran 15 of 18 clips clean and was cut by the clip-start rule after a start with 566 kernels to compile.
# CHAINPOST_SLACK=<s>: the seconds p1 keeps off the broker's deadline (8; 0 is safe: a clip starts only with 95 s left).
set -u
FULL=${1:?landed commit}; K=${2:?build key}; G=${3:-$(cd "$(dirname "$0")/../.." && pwd)}
D=$(cd "$(dirname "$0")" && pwd)
L=/mnt/raid/smarton/fasth3-d30u08; BOX=yyz2-d30u08
SSH="timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX"
FULL=$(git -C "$G" rev-parse "$FULL^{commit}") || { echo "CHAINPOST stop: no commit $1 in $G"; exit 0; }
SHA=${FULL:0:12}; T=$L/t1891/tree-$SHA; B=$L/build-$K
[ "$(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-build --key $FULL | grep -o -E '[0-9a-f]{12}' | head -n 1)" = "$K" ] \
  || { echo "CHAINPOST stop: the build key of $SHA is not $K"; exit 0; }
out=$(git -C "$G" diff --name-only c1386094baad $FULL -- models tests conftest.py pytest.ini tt_py_test_utils_common | grep -v '^models/tt_dit/')
[ -z "$out" ] || { echo "CHAINPOST stop: $SHA changes the tree outside models/tt_dit: $(echo $out | cut -c1-300)"; exit 0; }
$SSH "test -e $L/DONE-build-$K && test -d $B/build_Release/lib" || { echo "CHAINPOST stop: $B is not staged on the box"; exit 0; }
if ! $SSH "test -e $T/COMMIT"; then
  S=$(mktemp -d /tmp/t1891-post.XXXXXX) || exit 0
  git -C "$G" archive $FULL models/tt_dit | tar -x -C $S || { echo "CHAINPOST stop: git archive failed"; exit 0; }
  $SSH "cd $L/t1891 && rm -rf tree-$SHA.new && cp -al tree-07f7fdc43340 tree-$SHA.new && rm tree-$SHA.new/COMMIT" \
    || { echo "CHAINPOST stop: the hard-link copy failed"; exit 0; }
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp copy -- rsync -rl --checksum --delete --exclude=__pycache__ \
    $S/models/tt_dit/ $BOX:$T.new/models/tt_dit/ || { echo "CHAINPOST stop: the copy of models/tt_dit failed"; exit 0; }
  LIST="find models/tt_dit -name '*.py' -type f -print0 | xargs -0 sha256sum | LC_ALL=C sort -k2 | sha256sum | cut -c1-16"
  a=$(cd $S && bash -c "$LIST"); b=$($SSH "cd $T.new && $LIST")
  rm -rf $S
  [ -n "$a" ] && [ "$a" = "$b" ] || { echo "CHAINPOST stop: models/tt_dit differs after the copy (here $a, box ${b:-unread})"; exit 0; }
  $SSH "cd $L/t1891 && echo $FULL > tree-$SHA.new/COMMIT && mv tree-$SHA.new tree-$SHA" || { echo "CHAINPOST stop: the rename failed"; exit 0; }
  echo "CHAINPOST tree-$SHA staged: models/tt_dit Python files sha256 list $a on both sides"
fi
SEQ="T1891_LOAD=dit,traces T1891_TIMEOUT=60 T1891_SEEDS=41,42,42,42,43 T1891_VOICES=female6,male0,male0,female0,male1 T1891_UNTIMED=1 T1891_FIRST_CLIP_S=160"
KEYS="TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,T1891_KEEP=1,T1891_NEWVOICE=1,T1891_TAIL=40,T1891_TAIL_WHOLE=0,TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh,TT_METAL_KERNEL_PATH=$L/t1891/tree-c1386094baad"
rc() { timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "cat $L/t1891/rc/$1" 2>/dev/null; }
clips() { # the lowest clip count over the job's arms (0 with no clips_end row)
  timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX \
    "grep -h -o '\"kind\": \"clips_end\", \"clips\": [0-9]*' $L/t1891/out/$1/rows.jsonl | grep -o '[0-9]*\$' | sort -n | head -1" 2>/dev/null
}
clean() { # <tag> <least clips>
  local r c
  r=$(rc "$1"); c=$(clips "$1")
  echo "CHAINPOST $1 rc: ${r:-unread}, least clips ${c:-0} of $2, at $(TZ=America/Los_Angeles date +%H:%M) PST"
  [ "${r%% *}" = 0 ] && [ "${c:-0}" -ge "$2" ]
}
wait1908() { # task 1908 goes first (message id 6005): send only after two reads 40 s apart show no job of its kit
  # folder running or waiting; a queue that was not read (ssh) is not a clear read
  local i r clear=0
  for i in $(seq 1 360); do
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX \
      "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'"; r=$?
    if [ $r = 0 ]; then
      [ $clear = 0 ] && [ "$i" = 1 ] && echo "CHAINPOST wait: a task 1908 job runs or waits (order o939)"; clear=0; sleep 20
    elif [ $r = 1 ]; then
      clear=$((clear + 1)); [ $clear -ge 2 ] && return 0; sleep 40
    else
      clear=0; sleep 20
    fi
  done
}
job() { # <tag> <arm> <clips> <least clips> <title>: as chainfix.sh's job (a job stopped on time goes again, twice at most)
  local t i r
  for i in "" r2 r3; do
    t=$1$i
    case " ${CHAINPOST_SKIP:-} " in *" $t "*) echo "CHAINPOST $t: skipped by CHAINPOST_SKIP"; continue ;; esac
    if [ -n "$(rc "$t")" ]; then echo "CHAINPOST $t: already ran, not sent again"; else
      wait1908
      CHAINH_BUILD=$B CHAINH_QUIET=1 bash "$D/chainh.sh" "$t" $T $SHA "$2" 0 "$5" $SEQ T1891_CLIPS=$3 "T1891_KEYS=$KEYS,T1891_MESH=line"
    fi
    clean "$t" "$4" && return 0
    r=$(rc "$t")
    [ "${r%% *}" = 7 ] && timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "ls $L/t1891/out/$t/ | grep -q -E '^(cold-|stop$)'" \
      || { echo "CHAINPOST stop: $t is not clean, nothing more is sent"; exit 0; }
    echo "CHAINPOST $t was stopped on time before its clips (a cold kernel cache or a stop): the same job goes again"
  done
  echo "CHAINPOST stop: $1 did not end in 3 jobs, nothing more is sent"; exit 0
}
job p0 off 1 0 "t1891 p0: the landed head $SHA on build $K, serving's line fabric set, split off, one clip: the kernel cache of the new build"
[ "$(clips p0)" -ge 1 ] 2>/dev/null || job p0b off 1 1 "t1891 p0b: the landed head $SHA, split off, one clip (p0 ended before its clip)"
SEQ="$SEQ T1891_DL_SLACK=${CHAINPOST_SLACK:-8}" # clip 18 needs 95 s left at 14.3 s a clip on the line fabric (f2 ran 17 of 18 with the default 30)
job p1 on1 18 18 "t1891 p1: the landed head $SHA on build $K, split on by its key, serving's line fabric set, the 18-clip sequence"
echo "CHAINPOST done"
