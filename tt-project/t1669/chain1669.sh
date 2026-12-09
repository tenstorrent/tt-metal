#!/bin/bash
# Chain driver of task 1669 (project host side; a copy of task 1634's chain1634c.sh and chain1634.sh, reworked).
# Flash on MiniMax-H3, 10 s 1344x768, 6 forwards. Arms differ only by keys read when the pipeline is built, each arm
# its own process (its own model load) inside the job:
#   base (no key)   fac (MINIMAX_H3_FLASH_FACTORED=1)   wide (..FACTORED=1 MINIMAX_H3_FLASH_FACTORED_WIDE=1)
#   ff1 (..FACTORED=ff1)   qkv (..FACTORED=to_qkv)
# Stages, run in the order given; each stage sends device jobs of at most 570 s, each under `ttp lock <lane>` taken
# here after `ttp occupancy <lane> --step test`, the lock never held between jobs:
#   s    op-level spike, no clip (test_t1669_spike.py)                       -> post/SPIKE.txt
#   c1   first + last (ex4s-n243-f6-e): base + fac, warm clip then seeds 44 42 43   labels fl1669c-base, fl1669c-fac
#   c2   the same: wide + ff1   (fl1669c-wide, fl1669c-ff1)        c3   the same: qkv   (fl1669c-qkv)
#   t    twin check, to be run on the OTHER lane: base, warm clip + seed 44   label fl1669t-base
#   e1 e2 (e3 e4), a1 a2 (a3 a4)   step 3, ARM1669=<fac|wide|ff1|qkv> names the arm: base + that arm in one job;
#        e = first + last, a = text (mos-n243-f6-t); stage 1 (3) seeds 44 42 43, stage 2 (4) seeds 46 47 48, both into
#        the same two labels: fl1669e-base + fl1669e-<arm> for e1 e2; fl1669e2-base + fl1669e-<arm> for e3 e4 (a
#        second arm with a base of its own jobs); a likewise.
#   pic  rows1669.sh <ARM label> <BASE label> <case> for every pair of the stages done on this lane
# After every clip stage: the timed clips' frames are packed on the lane under the lane's lock, fetched with the
# records, and post1669.sh writes post/SEC-<stage>.txt (c1, t: also post/TWIN.txt).
# An arm that fails (job exit 6) is written to chain/<lane>/FAILED-<stage> and not sent again (RETRY1669=1 clears
# that); the other arm of the job still runs and its clips are fetched. A relaunch waits for a job an earlier launch
# left running, then sends only what is missing.
# The staged Python is a commit of the code worktree X (X1669, default /home/smarton/fasth3/data/t1669/exp): its HEAD,
# or SHA1669=<commit>; never uncommitted edits. It lands on the lane as t1669/tree-<12 hex>, a copy of the lane's
# tree-a29b7b89691c brought to that commit by checksum; the commit is in every job line and clip record.
# INPLACE1669=1 (default off): the frames stay on the lane. A clip stage then packs nothing and fetches only the small
# files (mp4, latent rows, sound, records), and pic runs rows1669.sh in place on this lane (ROWS1669_LANE=<lane>: the
# tools run there under the lane's lock, see rows1669.sh), a pair again while its exit is 7 (a hold ran out).
# No reset, no chip write, no sudo. Usage:
#   BOX1669=<lane> [ARM1669=<arm>] ttp detach <name> --idle-ok "waits on the lane lock" -- <this file> <stage>...
# Dry run (no ssh, no lock, no job; prints each stage's labels, plan and env files, and runs the local checks):
#   DRY1669=1 T1669_ROOT=<a scratch folder> [ARM1669=<arm>] <this file> <stage>...
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
D=${T1669_ROOT:-/home/smarton/fasth3/data/t1669}; CC=$D/chain
X=${X1669:-/home/smarton/fasth3/data/t1669/exp}
HERE=$(cd "$(dirname "$0")" && pwd); SELF=$HERE/chain1669.sh
DRY=${DRY1669:-}; [ "$DRY" = 1 ] || DRY=
INPLACE=${INPLACE1669:-}; [ "$INPLACE" = 1 ] || INPLACE=
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
CE=ex4s-n243-f6-e; CA=mos-n243-f6-t
TREED="models tests tt_py_test_utils_common conftest.py pytest.ini"
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
case ${1:-} in _job|_stage) BOX1669=$2; set -- "$1" "${@:3}" ;; esac  # inner modes: the lane is their first argument
BOX=${BOX1669:-yyz2-c21u08}
case $BOX in
yyz2-c21u08|yyz2-d30u08) T=/mnt/raid/smarton/fasth3-${BOX#yyz2-} ;;
*) echo "chain1669: BOX1669 is yyz2-c21u08 or yyz2-d30u08, not '$BOX'"; exit 2 ;;
esac
export BOX1669=$BOX
Q=$T/t1669; C=$CC/$BOX

if [ "${1:-}" = _job ]; then
  # inside the lane's lock: the arms of one job, one process each, sharing 570 s from the moment the lock was got.
  # A failed arm (6) does not stop the next arm. A stop (SIGTERM here) is passed to the box as a stop file; after a
  # stop or a lost ssh the lock is kept until the job has ended on the box.
  tag=$2; shift 2; t0=$(date +%s); rc=0; STOP=; told=
  trap 'STOP=1' TERM INT
  echo "chain1669 _job $tag on $BOX: overlay commit $(cat $C/SHA-now 2> /dev/null)"
  while [ $# -ge 3 ]; do
    label=$1; plan=$2; envf=$3; shift 3; bt=$tag-${label##*-}; mode=flash
    [ $label = spike ] && mode=spike
    left=$((570 - ($(date +%s) - t0)))
    if [ -n "$STOP" ] || [ $left -lt 150 ]; then
      echo "chain1669 _job arm $label r=7 not started ($left s left of 570${STOP:+, stop asked}); send again"
      [ $rc = 6 ] || rc=7; continue
    fi
    $SSH -n -o ServerAliveInterval=30 $BOX $Q/job1669.sh $mode $bt $left $label $plan $envf &
    sp=$!; r=0
    while kill -0 $sp 2> /dev/null; do
      wait $sp; r=$?
      if [ -n "$STOP" ] && [ -z "$told" ]; then told=1; $SSH -n $BOX "touch $Q/stop/$bt"; fi
    done
    echo "chain1669 _job arm $label r=$r at $(($(date +%s) - t0)) s"
    if [ $r = 255 ] || [ -n "$STOP" ]; then
      for _ in $(seq 42); do $SSH -n $BOX "flock -n $T/job.lock true" && break; sleep 15; done
      if [ $r = 255 ] || [ $r = 6 ]; then rc=$r; else rc=7; fi
      break
    fi
    case $r in
    0) ;;
    6) rc=6 ;;               # this arm failed: the next arm still runs
    7) [ $rc = 6 ] || rc=7 ;;  # stopped on time: the arms after it get their `not started` line
    *) rc=$r; break ;;       # 75 busy, 4 chips missing, 3 files missing, 2 usage: the lane, not the arm
    esac
  done
  echo "chain1669 _job $tag: rc=$rc after $(($(date +%s) - t0)) s"
  exit $rc
fi

if [ "${1:-}" = _stage ]; then
  # inside the lane's lock (the caller wraps this in `timeout 540`): the staging's CPU work on the lane host, nice 19
  K=$2; SHA=$3; S=$D/stage
  $SSH $BOX "[ -e $T/READY ] && mkdir -p $Q/tmp/stage $Q/stop $Q/tasks $Q/out $Q/jobs" || { echo "no READY file on $BOX, or mkdir failed"; exit 1; }
  if ! $SSH $BOX "[ \"\$(cat $Q/tree-$K/COMMIT 2> /dev/null)\" = $SHA ]"; then
    # the new tree starts as a copy of the lane's staged tree, so rsync sends the changed files only
    $SSH $BOX "rm -rf $Q/tree-$K.new; if [ -d $T/tree-a29b7b89691c ]; then nice -n 19 ionice -c3 cp -a $T/tree-a29b7b89691c $Q/tree-$K.new && rm -f $Q/tree-$K.new/COMMIT; else mkdir $Q/tree-$K.new; fi" || exit 1
    "${RS[@]}" -c --delete $S/tree-$K/ $BOX:$Q/tree-$K.new/ || exit 1
    "${RS[@]}" $S/tree-$K.sha256 $BOX:$Q/tmp/stage/ || exit 1
    $SSH $BOX "cd $Q/tree-$K.new && nice -n 19 ionice -c3 sha256sum -c --quiet $Q/tmp/stage/tree-$K.sha256 && echo $SHA > COMMIT && cd .. && mv tree-$K.new tree-$K" || exit 1
  fi
  (cd $S/small && "${RS[@]}" -R job1669.sh drive_flash1669.py test_t1669_spike.py pack1669.sh tasks/*-$K.env SHA256SUMS $BOX:$Q/tmp/stage/) || exit 1
  $SSH $BOX "cd $Q/tmp/stage && sha256sum -c --quiet SHA256SUMS && bash -n job1669.sh && bash -n pack1669.sh && chmod +x job1669.sh pack1669.sh \
    && for f in job1669.sh drive_flash1669.py test_t1669_spike.py pack1669.sh tasks/*-$K.env; do cp -p \$f $Q/\$f.new1669 && mv -f $Q/\$f.new1669 $Q/\$f || exit 1; done \
    && echo \"tree-$K: \$(cat $Q/tree-$K/COMMIT)\" && echo STAGE_OK"
  exit $?
fi

[ $# -ge 1 ] || { echo "usage: [BOX1669=<lane>] [ARM1669=<arm>] chain1669.sh <stage s|c1|c2|c3|t|e1..e4|a1..a4|pic>..."; exit 2; }
needcode=; clips=
for st in "$@"; do
  case $st in
  s) needcode=1 ;;
  c1|c2|c3) needcode=1; clips=1 ;;
  t) clips=1 ;;
  [ea][1-4]) needcode=1; clips=1
    case ${ARM1669:-} in fac|wide|ff1|qkv) ;; *) echo "stage $st: ARM1669=fac, wide, ff1 or qkv"; exit 2 ;; esac ;;
  pic) ;;
  *) echo "stage s, c1, c2, c3, t, e1..e4, a1..a4 or pic, not '$st'"; exit 2 ;;
  esac
done
mkdir -p $C $D/out $D/post || exit 1
exec 8> $C/chain1669.lock
flock -n 8 || { say "CHAIN_FAIL another chain1669 is alive on $BOX (it holds $C/chain1669.lock)"; exit 1; }
G=$(git -C $HERE rev-parse --show-toplevel) || { say "CHAIN_FAIL no git worktree at $HERE"; exit 1; }
# the guard of every clip stage: the picture rule is committed before a clip is made
if [ -n "$clips" ] && [ -z "$(git -C $G log -1 --format=%H -- tt-project/t1669/PICTURE-RULE.txt)" ]; then
  say "CHAIN_FAIL tt-project/t1669/PICTURE-RULE.txt has no commit in $G: no clip stage before the rule is committed"
  [ -n "$DRY" ] || exit 1
fi

# the overlay commit: X's HEAD (or SHA1669). A tree state seen before keeps the commit it was first staged under.
# Stage t alone (the twin check) takes the commit stage c1's base was made with.
onlyt=1; for st in "$@"; do case $st in t|pic) ;; *) onlyt= ;; esac; done
if [ -z "${SHA1669:-}" ] && [ -n "$onlyt" ] && [ -s $CC/label-fl1669c-base.key ]; then
  SHA1669=$(cut -d' ' -f2 $CC/label-fl1669c-base.key); say "twin check: the commit of fl1669c-base, $SHA1669"
fi
SHA=${SHA1669:-$(git -C $X rev-parse HEAD)} && SHA=$(git -C $X rev-parse --verify -q "$SHA^{commit}") \
  || { say "CHAIN_FAIL no commit to stage (X=$X, SHA1669=${SHA1669:-})"; exit 1; }
if [ -z "${SHA1669:-}" ] && [ -n "$(git -C $X status --porcelain -- $TREED)" ] && [ "${DIRTY_OK1669:-}" != 1 ]; then
  say "CHAIN_FAIL $X has changes in models/ or tests/ that are not committed: the job would run HEAD $SHA, not them (commit them, or DIRTY_OK1669=1 to run HEAD as it is)"; exit 1
fi
chg=$(git -C $X diff --name-only a29b7b89691c $SHA -- . ':!models' ':!tt-project' ':!tests' ':!tt_py_test_utils_common' ':!conftest.py' ':!pytest.ini' | head -n 5 | tr '\n' ' ')
if [ -n "$chg" ] && [ "${BUILD_OK1669:-}" != 1 ]; then
  say "CHAIN_FAIL commit $SHA changes files outside the staged Python tree against the lane's build a29b7b89691c ($chg): the lane's build may not serve it (BUILD_OK1669=1 if they are no build input)"; exit 1
fi
if [ -n "$needcode" ] && ! git -C $X grep -q 'class LowRankColParallelLinear' $SHA -- models/tt_dit/layers/linear.py; then
  say "CHAIN_FAIL commit $SHA has no LowRankColParallelLinear in models/tt_dit/layers/linear.py: the factored code is not committed in $X"; exit 1
fi
# the wide arm needs its key in the commit: without it the arm would be the fac arm under another name
HASWIDE=1; git -C $X grep -q MINIMAX_H3_FLASH_FACTORED_WIDE $SHA -- models/tt_dit || HASWIDE=
TK=$(for p in $TREED; do git -C $X rev-parse $SHA:$p; done | sha256sum | cut -c1-16)
if [ -s $CC/TK-$TK ]; then SHA=$(cat $CC/TK-$TK); else echo $SHA > $CC/TK-$TK; fi
K=${SHA:0:12}; echo $SHA > $C/SHA-now
git -C $X diff --name-only a29b7b89691c $SHA -- $TREED > $CC/OVERLAY-$K.txt 2> /dev/null
say "overlay commit $SHA (tree key $TK): $(wc -l < $CC/OVERLAY-$K.txt) files differ from the lane's tree a29b7b89691c ($CC/OVERLAY-$K.txt)"

locked() {  # locked <log> <command...>: the command under the lane's lock; a busy lane (75) is tried again every 3 min
  local log=$1 rc n=0; shift
  while :; do
    $TTP lock $BOX -- "$@" > $log 2>&1; rc=$?
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 40 ] && break
    say "the lane or its lock is busy (75), try $n; again in 3 min"; sleep 180
  done
  return $rc
}

# a job an earlier launch sent and never saw end: wait (read only) until the box's job lock is free, send nothing twice
tag=$(awk '$2 == "sent" { t = $3 } $2 == "end" && $3 == t { t = "" } END { print t }' $C/state 2> /dev/null)
if [ -n "$tag" ] && [ -z "$DRY" ]; then
  say "adopt: job $tag of an earlier launch has no end line; waiting until the job lock on $BOX is free"
  for _ in $(seq 60); do $SSH -n $BOX "flock -n $T/job.lock true" && break; sleep 15; done
  echo "x end $tag rc=adopted" >> $C/state
fi

prep() {  # project host: the tree of the commit with its sha256 list, the job files, the arms' env files
  local S=$D/stage a
  mkdir -p $S/small/tasks || return 1
  if [ ! -s $S/tree-$K.COMMIT ] && [ -z "$DRY" ]; then
    rm -rf $S/tree-$K; mkdir -p $S/tree-$K || return 1
    nice -n 19 git -C $X archive $SHA $TREED | nice -n 19 tar -x -C $S/tree-$K || return 1
    (cd $S/tree-$K && find . -type f -print0 | sort -z | xargs -0 nice -n 19 sha256sum > ../tree-$K.sha256) || return 1
    echo $SHA > $S/tree-$K.COMMIT
  fi
  cp $HERE/job1669.sh $HERE/drive_flash1669.py $HERE/test_t1669_spike.py $HERE/pack1669.sh $S/small/ || return 1
  # T1588_BUILD=1 in every arm: a weight leaf that is missing (a new factored layout) is built, not refused
  for a in base fac wide ff1 qkv spike; do
    { echo "T1593_TREE=tree-$K"
      case $a in fac|wide) echo MINIMAX_H3_FLASH_FACTORED=1 ;; ff1) echo MINIMAX_H3_FLASH_FACTORED=ff1 ;; qkv) echo MINIMAX_H3_FLASH_FACTORED=to_qkv ;; esac
      case $a in wide) echo MINIMAX_H3_FLASH_FACTORED_WIDE=1 ;; esac
      [ $a = spike ] || echo T1588_BUILD=1; } > $S/small/tasks/$a-$K.env
  done
  (cd $S/small && sha256sum job1669.sh drive_flash1669.py test_t1669_spike.py pack1669.sh tasks/*-$K.env > SHA256SUMS)
}
need=
for st in "$@"; do [ $st = pic ] || need=1; done
if [ -n "$need" ]; then
  prep || { say "CHAIN_FAIL stage: the local copy of commit $SHA failed"; exit 1; }
  if [ -n "$DRY" ]; then
    say "DRY: no tree made, nothing staged. The env files:"; (cd $D/stage/small/tasks && grep -H . *-$K.env)
  elif [ ! -e $C/STAGED-$K ] || ! cmp -s $D/stage/small/SHA256SUMS $C/SMALL-$K.sums; then
    n=0
    until locked $C/stage1669.log timeout -s TERM 540 $SELF _stage $BOX $K $SHA && grep -q '^STAGE_OK$' $C/stage1669.log; do
      n=$((n + 1)); [ $n -ge 3 ] && { say "CHAIN_FAIL stage: $(grep -a . $C/stage1669.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
      say "stage: not whole (try $n): $(grep -a . $C/stage1669.log | tail -n 1 | cut -c1-200)"; sleep 30
    done
    touch $C/STAGED-$K; cp $D/stage/small/SHA256SUMS $C/SMALL-$K.sums
  fi
  [ -n "$DRY" ] || say "stage: $BOX has t1669/tree-$K = commit $SHA, the job files and t1669/tasks/*-$K.env"
fi

job() {  # job <stage> <tag> <label plan env>...: one locked job; 0 done, 6 an arm failed, 7 send again, 255 ssh lost
  local st=$1 tag=$2 rc n=0; shift 2
  $SSH -n $BOX "[ -e $T/READY ]" || { say "$tag: $BOX has no READY file (or did not answer): nothing sent"; return 91; }
  echo "$st sent $tag $BOX $(date +%s)" >> $C/state; echo $tag >> $C/tags1669
  while :; do
    $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      $TTP lock $BOX -- $SELF _job $BOX $tag "$@" > $C/$tag.log 2>&1; rc=$?
    elif [ $rc != 75 ]; then
      say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=90; break
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 40 ] && break
    say "$tag: the lane is in use or its lock is busy (75), try $n; again in 3 min"; sleep 180
  done
  echo "$st end $tag rc=$rc" >> $C/state
  grep -aE 'job1669 .*(start|end|DONE|STOPPED|FAILED|arm )|chain1669 _job' $C/$tag.log 2> /dev/null | cut -c1-260
  say "$tag rc=$rc"
  return $rc
}
notdone() {  # notdone <plan> <label>...: TODO = the labels with a timed clip of the plan missing on the lane (read only)
  local plan=$1 toks= k out; shift
  for k in ${plan//,/ }; do case $k in w*) ;; *) toks="$toks $k" ;; esac; done
  out=$($SSH -n $BOX "for l in $*; do for k in $toks; do [ -e $Q/out/\$l/\$l-\$k.mp4 ] || { echo \$l; break; }; done; done; echo CHECKED") || return 1
  case $out in *CHECKED) ;; *) return 1 ;; esac
  TODO=$(echo "$out" | sed '/^CHECKED$/d' | tr '\n' ' ')  # sed, not grep -v: no line left is not a failure under pipefail
}
labelkey() {  # one label = one code state: a label with clips of another tree is refused
  local f=$CC/label-$1.key
  if [ -s $f ]; then
    [ "$(cut -d' ' -f1 $f)" = $TK ] || { say "label $1 has clips of another code state ($(cat $f)); now $TK $SHA. Move $D/out/$1 and the lane's t1669/out/$1 away with $f, or launch with SHA1669=$(cut -d' ' -f2 $f)"; return 1; }
  else echo "$TK $SHA" > $f; fi
}
run_block() {  # run_block <stage> <plan> <max jobs> <label>...: 0 = every label is done or failed as an arm
  local st=$1 plan=$2 max=$3 i=0 rc l todo tag args; shift 3
  [ "${RETRY1669:-}" = 1 ] && rm -f $C/FAILED-$st
  while :; do
    notdone $plan "$@" || { say "$st: $BOX did not answer the done check"; return 1; }
    todo=
    for l in $TODO; do grep -qx -- $l $C/FAILED-$st 2> /dev/null || todo="$todo $l"; done
    [ -n "${todo// /}" ] || break
    [ $i -lt $max ] || { say "$st: not done after $max jobs:$todo"; return 1; }
    for l in $todo; do labelkey $l || return 1; done
    i=$((i + 1)); args=()
    for l in $todo; do args+=($l $plan ${l##*-}-$K.env); done
    tag=k1669$st$i-$(date +%H%M%S)
    job $st $tag "${args[@]}"; rc=$?
    bash $HERE/fetch1669.sh records "$@" >> $C/fetch.log 2>&1 || say "$st: records not all fetched ($C/fetch.log)"
    sed -n 's/.*chain1669 _job arm \([a-z0-9-]*\) r=6 .*/\1/p' $C/$tag.log 2> /dev/null >> $C/FAILED-$st
    case $rc in 0|6|7|255) ;; *) say "$st: job failed rc=$rc ($C/$tag.log)"; return 1 ;; esac
  done
  if [ -s $C/FAILED-$st ]; then
    say "$st: ARM FAILED, not sent again (RETRY1669=1 sends it again): $(sort -u $C/FAILED-$st | tr '\n' ' ')"; ARMFAIL="$ARMFAIL $st"
  fi
  return 0
}
packfetch() {  # packfetch <stage> <case> <seeds a,b,c> <label>...: pack under the lane's lock (CPU, nice 19), then fetch
  local st=$1 cs=$2 seeds=$3 n=0 l labels=; shift 3
  for l in "$@"; do [ -s $D/out/$l/results.jsonl ] && labels="$labels $l"; done
  [ -n "$labels" ] || { say "$st: no label with a record: nothing to pack"; return 1; }
  if [ -n "$INPLACE" ]; then  # the frames stay on the lane: no pack, the small files only
    FETCH1669_SMALL=1 bash $HERE/fetch1669.sh clips $cs $seeds $labels > $C/fetchclips-$st.log 2>&1 || say "$st: fetch not whole: $(grep -a FAILED $C/fetchclips-$st.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
    say "$st: clips and latent rows are in $D/out, the frames stay on $BOX ($labels )"; return 0
  fi
  # whole = the PACK_END line is there (rc=1 with it: a clip was missing, the rest is packed)
  until { locked $C/pack-$st.log timeout -s TERM 560 $SSH -n $BOX "timeout -s TERM 520 nice -n 19 ionice -c3 bash $Q/pack1669.sh $cs $seeds $labels"; grep -q '^PACK_END' $C/pack-$st.log; }; do
    n=$((n + 1)); [ $n -ge 4 ] && { say "$st: pack not whole after $n tries: $(grep -a . $C/pack-$st.log | tail -n 1 | cut -c1-200)"; return 1; }
  done
  grep -q '^PACK_END rc=0' $C/pack-$st.log || say "$st: pack left clips out (a failed arm has none): $(grep -ac '^pack: ' $C/pack-$st.log) lines in $C/pack-$st.log"
  bash $HERE/fetch1669.sh clips $cs $seeds $labels > $C/fetchclips-$st.log 2>&1 || say "$st: fetch not whole: $(grep -a FAILED $C/fetchclips-$st.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
  say "$st: clips, latent rows and frames are in $D/out ($labels )"
}
clipstage() {  # clipstage <stage> <case> <seeds "a b c"> <labels to run "x y"> <table line "B=.. NAME=..">
  local st=$1 cs=$2 seeds=$3 run=$4 line=$5 s plan
  set -- $seeds; plan=w$cs-s$1
  for s in $seeds; do plan=$plan,$cs-s$s; done
  if [ -n "$DRY" ]; then
    say "DRY $st on $BOX: one job, arms in this order:"
    for s in $run; do echo "    $Q/job1669.sh flash <tag>-${s##*-} <s left of 570> $s $plan ${s##*-}-$K.env"; done
    echo "    then: pack1669.sh $cs ${seeds// /,} $run; fetch; post1669.sh $st with the line: $cs $line"; return 0
  fi
  run_block $st $plan 3 $run || return 1
  echo "$cs $line" > $C/LABELS-$st
  packfetch $st $cs ${seeds// /,} $run
  bash $HERE/post1669.sh $st > $C/post-$st.log 2>&1; say "post $st rc=$?: $D/post/SEC-$st.txt$(case $st in c1|t) echo ", $D/post/TWIN.txt" ;; esac)"
}
spike() {
  local i=0 rc=1 tag O=$D/out/spike-$K-$BOX
  [ -z "$DRY" ] || { say "DRY s on $BOX: $Q/job1669.sh spike <tag>-spike <s left of 570> spike - spike-$K.env; rows to $O/spike.jsonl, table $D/post/SPIKE.txt"; return 0; }
  mkdir -p $O
  while [ $i -lt 3 ]; do
    i=$((i + 1)); tag=k1669s$i-$(date +%H%M%S); job s $tag spike - spike-$K.env; rc=$?
    "${RS[@]}" --include='spike.jsonl' --include='spike.complete' --exclude='*' $BOX:$Q/out/spike-$K/ $O/ >> $C/fetch.log 2>&1 || say "s: rows not fetched ($C/fetch.log)"
    "${RS[@]}" $BOX:$Q/jobs/$tag-spike/spike.log $O/$tag.spike.log >> $C/fetch.log 2>&1 || true
    [ $rc = 7 ] || [ $rc = 255 ] || break
  done
  python3 -I $HERE/spikerows1669.py $O/spike.jsonl "$BOX, overlay commit $SHA, job rc=$rc" > $D/post/SPIKE.txt 2>&1
  say "s: rc=$rc after $i jobs; $(grep -ac . $O/spike.jsonl 2> /dev/null) row lines; table $D/post/SPIKE.txt"
  grep -a '^wide=True' $D/post/SPIKE.txt | cut -c1-300
  [ $rc = 0 ]
}
pic() {  # the picture rows of every pair of the stages done on this lane; rows1669.sh is another helper's file
  local f cs line base x arm s seeds seen=" " rc n
  [ -e $HERE/rows1669.sh ] || { say "pic: $HERE/rows1669.sh is not there: no picture rows made"; return 0; }
  for f in $C/LABELS-*; do
    [ -s $f ] || continue
    read -r cs line < $f; base=
    for x in $line; do
      [ -n "$base" ] || { base=${x#*=}; continue; }
      arm=${x#*=}
      case $seen in *" $arm:$base "*) continue ;; esac
      seen="$seen$arm:$base "
      seeds=
      for s in 44 42 43 46 47 48; do  # the seeds both arms have frames of
        if [ -n "$INPLACE" ]; then  # the frames are on the lane (rows1669.sh checks them there): the seeds with both records here
          [ -s $D/out/$arm/$arm-$cs-s$s.json ] && [ -s $D/out/$base/$base-$cs-s$s.json ] && seeds="$seeds $s"; continue
        fi
        [ -s $D/out/$arm/frames/$arm-$cs-s$s.yuv ] && [ -s $D/out/$base/frames/$base-$cs-s$s.yuv ] && seeds="$seeds $s"
      done
      [ -n "$seeds" ] || { say "pic: $arm and $base share no seed with frames on this host: skipped"; continue; }
      [ -z "$DRY" ] || { say "DRY pic: ${INPLACE:+ROWS1669_LANE=$BOX }T1669_SEEDS=\"${seeds# }\" rows1669.sh $arm $base $cs"; continue; }
      if [ -n "$INPLACE" ]; then
        rc=7; n=0
        while [ $rc = 7 ] && [ $n -lt 6 ]; do
          n=$((n + 1)); ROWS1669_LANE=$BOX T1669_SEEDS="${seeds# }" bash $HERE/rows1669.sh $arm $base $cs >> $C/rows-$arm.log 2>&1 < /dev/null; rc=$?
        done
        say "pic: in place on $BOX, rows1669.sh $arm $base $cs (seeds${seeds}) rc=$rc after $n runs ($C/rows-$arm.log)"; continue
      fi
      T1669_SEEDS="${seeds# }" bash $HERE/rows1669.sh $arm $base $cs > $C/rows-$arm.log 2>&1 < /dev/null
      say "pic: rows1669.sh $arm $base $cs (seeds${seeds}) rc=$? ($C/rows-$arm.log)"
    done
  done
}
ARMFAIL=
for st in "$@"; do
  case $st in
  s) spike ;;
  c1) clipstage c1 $CE "44 42 43" "fl1669c-base fl1669c-fac" "B=fl1669c-base FAC=fl1669c-fac" ;;
  c2)
    if [ -n "$HASWIDE" ]; then clipstage c2 $CE "44 42 43" "fl1669c-wide fl1669c-ff1" "B=fl1669c-base WIDE=fl1669c-wide FF1=fl1669c-ff1"
    else
      say "c2: commit $SHA has no MINIMAX_H3_FLASH_FACTORED_WIDE in models/tt_dit: the wide arm is NOT run (it would be the fac arm again); ff1 alone. Send c2 again once the key is committed."
      clipstage c2 $CE "44 42 43" "fl1669c-ff1" "B=fl1669c-base FF1=fl1669c-ff1"
    fi ;;
  c3) clipstage c3 $CE "44 42 43" "fl1669c-qkv" "B=fl1669c-base QKV=fl1669c-qkv" ;;
  t)
    if grep -q '^c[123] sent' $C/state 2> /dev/null; then say "stage t is the twin check: run it on the other lane, not on $BOX where the c stages ran"; false
    else clipstage t $CE "44" "fl1669t-base" "B=fl1669t-base"; fi ;;
  [ea][1-4])
    cell=${st:0:1}; n=${st:1}; arm=$ARM1669; cs=$CE; [ $cell = a ] && cs=$CA
    pair=; [ $n -ge 3 ] && pair=2
    seeds="44 42 43"; [ $((n % 2)) = 0 ] && seeds="46 47 48"
    f=$C/ARM-$cell${pair:-1}
    if [ $arm = wide ] && [ -z "$HASWIDE" ]; then say "stage $st: commit $SHA has no MINIMAX_H3_FLASH_FACTORED_WIDE in models/tt_dit: no wide arm"; false
    elif [ -s $f ] && [ "$(cat $f)" != $arm ]; then say "stage $st: this pair of stages ran ARM1669=$(cat $f), not $arm (a second arm: stages ${cell}3 ${cell}4)"; false
    else echo $arm > $f; clipstage $st $cs "$seeds" "fl1669$cell$pair-base fl1669$cell-$arm" "B=fl1669$cell$pair-base ${arm^^}=fl1669$cell-$arm"; fi ;;
  pic) pic ;;
  esac || { say "CHAIN_FAIL stage $st on $BOX"; exit 1; }
  say "stage $st: done"
done
if [ -n "$ARMFAIL" ]; then say "CHAIN_DONE $* on $BOX, but an arm FAILED in:$ARMFAIL"; exit 6; fi
say "CHAIN_DONE $* on $BOX"
