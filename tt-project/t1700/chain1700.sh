#!/bin/bash
# Chain driver of task 1700 (project host side; from task 1686's chain1686.sh).
# Flash on MiniMax-H3, 10 s text 1344x768, 6 forwards, case mos-n243-f6-t, seeds 44 42 43, one code state for every
# arm. A label's ending names its arm; every label is its own process (its own model load):
#   stock           no key (the job script runs it with MINIMAX_H3_LOWRES_STEPS=0, as task 1686's stock ran)
#   lofi-56         MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6        lofi-last  MINIMAX_H3_SDPA_LOFI_FORWARDS=6
#   lofi-456        MINIMAX_H3_SDPA_LOFI_FORWARDS=4,5,6      lofi-3456  MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6
#                   (task 1700's arms E and F; the arms and stages above and below them are task 1693's, kept)
#   lr23            MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 (the first forward at two-thirds size)
#   lr23-lofi-56    lr23's keys and T1700_FORCE_LOFI=5,6: the driver's hook sets the clip's forwards 5 and 6 to LoFi
#                   (the pipeline's own LoFi key does nothing on the full-size stage after a low-res forward)
#   lr23-lofi-last  lr23's keys and T1700_FORCE_LOFI=6
#   blocks          seconds only: one process, the keys switched per block (A stock, B lr23, C LoFi by the pipeline's
#                   key, D lr23 + LoFi by the hook, E LoFi on 4,5,6, F LoFi on 3,4,5,6, both by the pipeline's key);
#                   T1700_BLOCK_LOFI=<LOFI1700: 5,6 (default) or 6> is the list of blocks C and D
# Stages, run in the order given. A chain works on one lane (BOX1700) and takes that lane's lock alone, per job: the
# lock is never held between jobs and never while another box is waited for. Each device job is 570 s at most, sent
# after `ttp occupancy <lane> --step test` under `ttp lock <lane>`:
#   j1   on yyz2-c21u08 only. stock + lofi-56: warm clip, then seeds 44 42 43     labels fl1700a-stock, fl1700a-lofi-56
#        Then this stock against task 1693's stock per seed (latent, frames and audio sha256, stockeq1700.py):
#        post/STOCK-EQ.txt. Not equal: the chain ends with CHAIN_FAIL stock-differs and no later stage runs.
#   e1   on yyz2-c21u08 only. Task 1700's picture job: stock + lofi-456 + lofi-3456, warm clip, then seeds 44 42 43
#        labels fl1700a-stock, fl1700a-lofi-456, fl1700a-lofi-3456. Then the same stock compare as after j1.
#   e2   on yyz2-c21u08 only. The second scene (sc1s-n243-f6-t), a data read for the background rows: stock + lofi-56
#        + lofi-456 + lofi-3456, warm clip, then seeds SEEDS1700B (default "44 42")
#        labels fl1700d-stock, fl1700d-lofi-56, fl1700d-lofi-456, fl1700d-lofi-3456. No stock compare. A job that
#        ends with clips missing does not fail the chain here: the stage goes on with the clips that are there.
#   j2   on yyz2-c21u08 only. lr23 + lr23-lofi-56, the same plan             labels fl1700b-lr23, fl1700b-lr23-lofi-56
#   j3   on yyz2-c21u08 only; the fallback, run only when asked. lofi-last + lr23-lofi-last, the same plan
#                                                              labels fl1700c-lofi-last, fl1700c-lr23-lofi-last
#   s1   on yyz2-d30u08 only. The seconds job: arm blocks, one process                        label fl1700s-blocks
#        PLAN1700S="A C E F A C E F" (default): the blocks in order, 3 clips each (seeds 44 42 43), the process's
#        warm clip in the first. LABEL1700S=<label> (default fl1700s-blocks; a second seconds job: fl1700t-blocks).
#   pic  rows1700.sh <ARM label> <BASE label> <case> for every pair of the clip stages done on this lane, the base
#        the stage's stock (fl1700a-stock; e2: fl1700d-stock, and no RULE file) (post/QUAL-<ARM>-vs-<BASE>.txt and the look videos; rows1700.sh runs the tools on the
#        CPU host under its shared lock at nice 19), then scatter1700.py --allow ALLOW-rule.json on the table:
#        post/RULE-<ARM>-vs-<BASE>.txt, every seed's read against the rule's number (a seed decides, no mean)
# After a clip stage (j1-j3, e1, e2): the timed clips' frames are packed on the lane under the lane's lock, fetched with the
# records, and post1700.sh writes post/SEC-<stage>.txt. After s1: the records and the mp4 are fetched (the blocks arm
# keeps no frames) and post1700.sh writes post/SEC-<label>.txt.
# An arm that fails (job exit 6) is written to chain/<lane>/FAILED-<stage> and not sent again (RETRY1700=1 clears
# that); the other arm of the job still runs and its clips are fetched. A relaunch waits for a job an earlier launch
# left running, then sends only the labels with a timed clip missing. A stage sends one job; MAXJOBS1700=<n> allows
# more (a clip stage: until every timed clip is there). A blocks label is run once: a run the clock cut short keeps
# its clips and is not sent again.
# Waiting: a try that finds the lane in use or its lock busy (75) is made again every 30 s; after 15 minutes of such
# waiting in total the chain prints a line starting LOCK-NOT-OURS-15MIN and exits 75 (launch it again later).
# Code: SHA1700=<commit> (default d9649bb06011), never uncommitted edits, of the worktree this file is in (X1700
# names another). Its Python lands on the lane as t1700/tree-<12 hex>, a copy of the lane's tree-a29b7b89691c brought
# to that commit by checksum; the commit is in every job line and clip record.
# Build: BUILD1700=<build key> (default a29b7b89691c, the lane's build). The commit may differ from the build's commit
# only in the staged Python tree (and *.md): a commit with C++ changes needs BUILD1700=<a build of it>, which
# stagebuild1700.sh puts on the lane as build-<key> with DONE-build-<key>. Device kernel sources (ttnn/cpp, ttnn/api,
# tt_metal) are read from that build folder, so for a build other than a29b7b89691c the staging here also checks
# every file of those three paths in build-<key> against the commit <key> by sha256, sends the missing ones, and
# refuses when one differs (KSRC_FIX1700=1 replaces them); the jobs check a short list again before the device opens.
# INPLACE1700=1 (default off): the frames stay on the lane. A clip stage then packs nothing and fetches only the small
# files (mp4, latent rows, sound, records), and pic runs rows1700.sh in place on this lane (ROWS1700_LANE=<lane>: the
# tools run there under the lane's lock, see rows1700.sh), a pair again while its exit is 7 (a hold ran out).
# No reset, no chip write, no sudo. Usage:
#   BOX1700=<lane> [SHA1700=<commit> BUILD1700=<build key>] ttp detach <name> --idle-ok "waits on the lane lock" -- <this file> <stage>...
# Dry run (no ssh, no lane or host lock, no job; prints each stage's labels, plan and env files, and runs the local
# checks; the stock compare runs when the scratch folder holds records of fl1700a-stock):
#   DRY1700=1 T1700_ROOT=<a scratch folder> <this file> <stage>...
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}; CC=$D/chain
HERE=$(cd "$(dirname "$0")" && pwd); SELF=$HERE/chain1700.sh
DRY=${DRY1700:-}; [ "$DRY" = 1 ] || DRY=
INPLACE=${INPLACE1700:-}; [ "$INPLACE" = 1 ] || INPLACE=
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
# kernel sources into a build folder: by checksum, no delete, no change of times or modes
RK=(nice -n 19 rsync -rlc --partial --itemize-changes --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
CA=mos-n243-f6-t
CB=sc1s-n243-f6-t  # the second scene (stage e2)
LANEBUILD=a29b7b89691c
TREED="models tests tt_py_test_utils_common conftest.py pytest.ini"
KSRCD="ttnn/cpp ttnn/api tt_metal"
SDH=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa_streaming_common.hpp
SMALLF="job1700.sh drive_flash1700.py pack1700.sh"
LOCKMAX=${LOCKMAX1700:-900}  # seconds of waiting for the lane or its lock, summed over the chain
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
armof() {  # the arm a label ends in, the longest ending first
  case $1 in *-lr23-lofi-56) echo lr23-lofi-56 ;; *-lr23-lofi-last) echo lr23-lofi-last ;;
  *-lofi-3456) echo lofi-3456 ;; *-lofi-456) echo lofi-456 ;; *-lofi-56) echo lofi-56 ;;
  *-lofi-last) echo lofi-last ;; *-lr23) echo lr23 ;; *-stock) echo stock ;; *-blocks) echo blocks ;; *) echo unknown ;; esac
}
case ${1:-} in _job|_stage) BOX1700=$2; set -- "$1" "${@:3}" ;; esac  # inner modes: the lane is their first argument
BOX=${BOX1700:-yyz2-c21u08}
case $BOX in
yyz2-c21u08|yyz2-d30u08) T=/mnt/raid/smarton/fasth3-${BOX#yyz2-} ;;
*) echo "chain1700: BOX1700 is yyz2-c21u08 or yyz2-d30u08, not '$BOX'"; exit 2 ;;
esac
export BOX1700=$BOX
Q=$T/t1700; C=$CC/$BOX

if [ "${1:-}" = _job ]; then
  # inside the lane's lock: the arms of one job, one process each, sharing 570 s from the moment the lock was got.
  # A failed arm (6) does not stop the next arm. A stop (SIGTERM here) is passed to the box as a stop file; after a
  # stop or a lost ssh the lock is kept until the job has ended on the box.
  tag=$2; shift 2; t0=$(date +%s); rc=0; STOP=; told=
  trap 'STOP=1' TERM INT
  echo "chain1700 _job $tag on $BOX: overlay commit $(cat $C/SHA-now 2> /dev/null)"
  if [ $BOX = yyz2-d30u08 ]; then  # Quad's tray-test soak hands the box to the lock's holder (job1667.sh): wait for it first
    $SSH -n -o ServerAliveInterval=30 $BOX $Q/job1700.sh soak $tag; r=$?
    echo "chain1700 _job soak gate r=$r after $(($(date +%s) - t0)) s"
    [ $r = 0 ] || { echo "chain1700 _job $tag: rc=$r after $(($(date +%s) - t0)) s"; exit $r; }
    t0=$(date +%s)
  fi
  while [ $# -ge 3 ]; do
    label=$1; plan=$2; envf=$3; shift 3; bt=$tag-$(armof $label)
    left=$((570 - ($(date +%s) - t0)))
    if [ -n "$STOP" ] || [ $left -lt 150 ]; then
      echo "chain1700 _job arm $label r=7 not started ($left s left of 570${STOP:+, stop asked}); send again"
      [ $rc = 6 ] || rc=7; continue
    fi
    $SSH -n -o ServerAliveInterval=30 $BOX $Q/job1700.sh flash $bt $left $label $plan $envf &
    sp=$!; r=0
    while kill -0 $sp 2> /dev/null; do
      wait $sp; r=$?
      if [ -n "$STOP" ] && [ -z "$told" ]; then told=1; $SSH -n $BOX "touch $Q/stop/$bt"; fi
    done
    echo "chain1700 _job arm $label r=$r at $(($(date +%s) - t0)) s"
    if [ $r = 255 ] || [ -n "$STOP" ]; then
      for _ in $(seq 42); do $SSH -n $BOX "flock -n $T/job.lock true" && break; sleep 15; done
      if [ $r = 255 ] || [ $r = 6 ]; then rc=$r; else rc=7; fi
      break
    fi
    case $r in
    0) ;;
    6) rc=6 ;;               # this arm failed: the next arm still runs
    7) [ $rc = 6 ] || rc=7 ;;  # stopped on time: the arms after it get their `not started` line
    *) rc=$r; break ;;       # 75 busy, 4 chips missing, 3 files missing or refused, 2 usage: the lane, not the arm
    esac
  done
  echo "chain1700 _job $tag: rc=$rc after $(($(date +%s) - t0)) s"
  exit $rc
fi

if [ "${1:-}" = _stage ]; then
  # inside the lane's lock (the caller wraps this in `timeout 540`): the staging's CPU work on the lane host, nice 19
  K=$2; SHA=$3; BK=$4; FIX=${5:-0}; S=$D/stage; ks=
  $SSH $BOX "[ -e $T/READY ] && mkdir -p $Q/tmp/stage $Q/stop $Q/tasks $Q/out $Q/jobs" || { echo "no READY file on $BOX, or mkdir failed"; exit 1; }
  if ! $SSH $BOX "[ \"\$(cat $Q/tree-$K/COMMIT 2> /dev/null)\" = $SHA ]"; then
    # the new tree starts as a copy of the lane's staged tree, so rsync sends the changed files only
    $SSH $BOX "rm -rf $Q/tree-$K.new; if [ -d $T/tree-$LANEBUILD ]; then nice -n 19 ionice -c3 cp -a $T/tree-$LANEBUILD $Q/tree-$K.new && rm -f $Q/tree-$K.new/COMMIT; else mkdir $Q/tree-$K.new; fi" || exit 1
    "${RS[@]}" -c --delete $S/tree-$K/ $BOX:$Q/tree-$K.new/ || exit 1
    "${RS[@]}" $S/tree-$K.sha256 $BOX:$Q/tmp/stage/ || exit 1
    $SSH $BOX "cd $Q/tree-$K.new && nice -n 19 ionice -c3 sha256sum -c --quiet $Q/tmp/stage/tree-$K.sha256 && echo $SHA > COMMIT && cd .. && mv tree-$K.new tree-$K" || exit 1
  fi
  if [ $BK != $LANEBUILD ]; then
    # Another build: its folder is where the device kernels' sources are read from (TT_METAL_HOME). Every file of
    # $KSRCD of commit $BK is checked there by sha256; missing ones are sent; one that differs means the build was
    # not made from that commit, and the stage stops (KSRC_FIX1700=1: replaced, said in the log).
    ks=tasks/ksrc-$BK.sha256; L=$Q/tmp/stage/ksrc-$BK
    $SSH $BOX "[ -e $T/DONE-build-$BK ] && [ -s $T/build-$BK/ttnn/ttnn/_ttnn.so ]" \
      || { echo "KSRC-NO-BUILD $BOX has no finished build-$BK (marker DONE-build-$BK and ttnn/ttnn/_ttnn.so): stage it first with stagebuild1700.sh $BOX $T $BK"; exit 1; }
    "${RS[@]}" $S/ksrc-$BK.sha256 $BOX:$L.sha256 || exit 1
    kcheck() {  # prints: KSRC_CHECKED <files that differ> <files missing>, then up to 5 names that differ
      $SSH $BOX "cd $T/build-$BK && { LC_ALL=C nice -n 19 ionice -c3 sha256sum -c --quiet $L.sha256 > $L.check 2> /dev/null; echo KSRC_CHECKED \$(grep -c ': FAILED\$' $L.check) \$(grep -c ': FAILED open or read\$' $L.check); grep ': FAILED\$' $L.check | head -n 5; }"
    }
    out=$(kcheck) || { echo "the kernel-source check on $BOX did not run"; exit 1; }
    read -r w ndiff nmiss <<< "$(echo "$out" | grep '^KSRC_CHECKED ')"
    [ "$w" = KSRC_CHECKED ] && [[ $ndiff =~ ^[0-9]+$ ]] && [[ $nmiss =~ ^[0-9]+$ ]] \
      || { echo "the kernel-source check on $BOX gave no count: $(echo "$out" | head -n 2 | tr '\n' ' ' | cut -c1-200)"; exit 1; }
    echo "kernel sources: build-$BK on $BOX against commit $BK, $(wc -l < $S/ksrc-$BK.sha256) files of $KSRCD: $ndiff differ, $nmiss missing"
    if [ $ndiff != 0 ] && [ "$FIX" != 1 ]; then
      echo "KSRC-DIFFER build-$BK on $BOX holds $ndiff source files that are not commit $BK's, so its _ttnn.so may not be that commit's either: $(echo "$out" | sed 1d | tr '\n' ' ' | cut -c1-400). Build and stage it again from a clean checkout of $BK (KSRC_FIX1700=1 replaces the files instead)"
      exit 1
    fi
    if [ $ndiff != 0 ] || [ $nmiss != 0 ]; then
      "${RK[@]}" $S/ksrc-$BK/ $BOX:$T/build-$BK/ > $S/ksrc-$BK.sent 2>&1 || { echo "kernel sources: rsync to $BOX failed: $(tail -n 2 $S/ksrc-$BK.sent | tr '\n' ' ' | cut -c1-200)"; exit 1; }
      echo "KSRC-SENT $(grep -c '^<f' $S/ksrc-$BK.sent) files into build-$BK on $BOX ($ndiff replaced, $nmiss were missing; list $S/ksrc-$BK.sent)"
      out=$(kcheck) || exit 1
      case $out in "KSRC_CHECKED 0 0"*) ;; *) echo "kernel sources: build-$BK on $BOX is still not commit $BK after the copy: $(echo "$out" | tr '\n' ' ' | cut -c1-300)"; exit 1 ;; esac
    fi
    echo "KSRC_OK build-$BK on $BOX holds the $KSRCD of commit $BK"
  fi
  (cd $S/small && "${RS[@]}" -R $SMALLF tasks/*-$K-$BK.env $ks SHA256SUMS $BOX:$Q/tmp/stage/) || exit 1
  $SSH $BOX "cd $Q/tmp/stage && sha256sum -c --quiet SHA256SUMS && bash -n job1700.sh && bash -n pack1700.sh && chmod +x job1700.sh pack1700.sh \
    && for f in $SMALLF tasks/*-$K-$BK.env $ks; do cp -p \$f $Q/\$f.new1700 && mv -f $Q/\$f.new1700 $Q/\$f || exit 1; done \
    && echo \"tree-$K: \$(cat $Q/tree-$K/COMMIT)\" && echo STAGE_OK"
  exit $?
fi

[ $# -ge 1 ] || { echo "usage: [BOX1700=<lane>] [SHA1700=<commit> BUILD1700=<build key>] chain1700.sh <stage j1|j2|j3|e1|e2|s1|pic>..."; exit 2; }
# needlofi: a stage with an arm on the pipeline's LoFi key; needlr: one with a low-res arm (and the driver's hook).
# A picture stage (j1-j3, e1, e2) runs on yyz2-c21u08 alone, the seconds job on yyz2-d30u08 alone: refused before any work.
needlofi=; needlr=; clips=
for st in "$@"; do
  case $st in
  j1) clips=1; needlofi=1; only=yyz2-c21u08 ;;
  j2) clips=1; needlr=1; only=yyz2-c21u08 ;;
  j3) clips=1; needlofi=1; needlr=1; only=yyz2-c21u08 ;;
  e1) clips=1; needlofi=1; only=yyz2-c21u08 ;;
  e2) clips=1; needlofi=1; only=yyz2-c21u08
    [[ "${SEEDS1700B:-44 42}" =~ ^4[234](\ 4[234]){0,2}$ ]] || { say "CHAIN_FAIL SEEDS1700B is one to three of 44 42 43 with blanks between, not '${SEEDS1700B:-}'"; exit 2; } ;;
  s1) clips=1; needlofi=1; needlr=1; only=yyz2-d30u08 ;;
  pic) only=$BOX ;;
  *) echo "stage j1, j2, j3, e1, e2, s1 or pic, not '$st'"; exit 2 ;;
  esac
  [ $only = $BOX ] || { say "CHAIN_FAIL stage $st runs on $only only, not on $BOX: nothing sent"; exit 2; }
done
LOFI=${LOFI1700:-5,6}
case $LOFI in 5,6|6) ;; *) say "CHAIN_FAIL LOFI1700 is 5,6 or 6, not '$LOFI'"; exit 2 ;; esac
mkdir -p $C $D/out $D/post || exit 1
if [ -z "$DRY" ]; then  # one chain a lane; a dry run takes no lock at all, not this file's either
  exec 8> $C/chain1700.lock
  flock -n 8 || { say "CHAIN_FAIL another chain1700 is alive on $BOX (it holds $C/chain1700.lock)"; exit 1; }
fi
G=$(git -C $HERE rev-parse --show-toplevel) || { say "CHAIN_FAIL no git worktree at $HERE"; exit 1; }
X=${X1700:-$G}
# the guard of every device stage: the picture rule and its numbers are committed before a clip is made
if [ -n "$clips" ]; then
  for f in tt-project/t1700/RULE.md tt-project/t1700/RULE-1686.md tt-project/t1700/ALLOW-rule.json; do
    [ -n "$(git -C $G log -1 --format=%H -- $f)" ] && continue
    say "CHAIN_FAIL $f has no commit in $G: no device stage before the rule is committed"
    [ -n "$DRY" ] || exit 1
  done
fi

# the overlay commit: SHA1700, else d9649bb06011. A tree state seen before keeps the commit it was first staged under.
SHA=$(git -C $X rev-parse --verify -q "${SHA1700:-d9649bb06011}^{commit}") \
  || { say "CHAIN_FAIL no commit to stage (X=$X, SHA1700=${SHA1700:-d9649bb06011})"; exit 1; }
BUILD=${BUILD1700:-$LANEBUILD}
[[ $BUILD =~ ^[0-9a-f]{12}$ ]] || { say "CHAIN_FAIL BUILD1700 is a build key of 12 hex digits, not '$BUILD'"; exit 1; }
BSHA=$(git -C $X rev-parse --verify -q "$BUILD^{commit}") && [ "${BSHA:0:12}" = $BUILD ] \
  || { say "CHAIN_FAIL build key $BUILD is not the first 12 digits of a commit of $X"; exit 1; }
# the build must serve the commit: outside the staged Python tree (and *.md) the two may not differ. So a commit with
# C++ changes is taken only with BUILD1700 = a build of that code, never on the lane's a29b7b89691c.
chg=$(git -C $X diff --name-only $BUILD $SHA -- . ':!models' ':!tt-project' ':!tests' ':!tt_py_test_utils_common' ':!conftest.py' ':!pytest.ini' ':!*.md' | head -n 5 | tr '\n' ' ')
if [ -n "$chg" ]; then
  say "CHAIN_FAIL commit $SHA differs from the commit of build $BUILD outside the staged Python tree ($chg): that build does not serve it. Give BUILD1700=<the key of a build of that code> (stagebuild1700.sh puts it on the lane)"; exit 1
fi
# the arms' keys must be code of the commit: a key it does not read would run stock under the arm's name, without an
# error. The key names: the LoFi forwards in the Flash pipeline; the low-res steps in the base pipeline; the low-res
# scale in policy.py, read by the base pipeline as LOWRES_SCALE_ENV. The force arms need the two hooks the driver
# wraps (they tell it the stage and the step) and the model's own setter.
reads() {  # reads <what would go wrong> <text> <file of the commit>
  git -C $X grep -q -e "$2" $SHA -- "$3" || { say "CHAIN_FAIL commit $SHA has no '$2' in $3: $1"; exit 1; }
}
PD=models/tt_dit/pipelines/minimax_h3
if [ -n "$needlofi" ]; then
  reads "a LoFi arm would be stock under another name" MINIMAX_H3_SDPA_LOFI_FORWARDS $PD/pipeline_minimax_h3_flash.py
fi
if [ -n "$needlr" ]; then
  reads "a low-res arm would be stock under another name" MINIMAX_H3_LOWRES_STEPS $PD/pipeline_minimax_h3.py
  reads "a low-res arm would not run at two-thirds size" MINIMAX_H3_LOWRES_SCALE $PD/policy.py
  reads "the pipeline would not read the low-res scale" LOWRES_SCALE_ENV $PD/pipeline_minimax_h3.py
  reads "the driver's hook could not tell the stages apart" "def _before_denoise" $PD/pipeline_minimax_h3.py
  reads "the driver's hook would not run before a forward" "def _before_step" $PD/pipeline_minimax_h3.py
  reads "the hook could not set a forward to LoFi" "def set_sdpa_matmul_fidelity" models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py
fi
TK=$(for p in $TREED; do git -C $X rev-parse $SHA:$p; done | sha256sum | cut -c1-16)
if [ -s $CC/TK-$TK ]; then SHA=$(cat $CC/TK-$TK); else echo $SHA > $CC/TK-$TK; fi
K=${SHA:0:12}; echo $SHA > $C/SHA-now
git -C $X diff --name-only $LANEBUILD $SHA -- $TREED > $CC/OVERLAY-$K.txt 2> /dev/null
say "overlay commit $SHA (tree key $TK) on build $BUILD: $(wc -l < $CC/OVERLAY-$K.txt) files differ from the lane's tree $LANEBUILD ($CC/OVERLAY-$K.txt)"

WAITED=0
lockwait() {  # lockwait <what> <s the busy try took>: 0 = try again (after a nap); 1 = 15 min of waiting are used up
  local nap=30
  WAITED=$((WAITED + $2))
  if [ $WAITED -ge $LOCKMAX ]; then
    echo "LOCK-NOT-OURS-15MIN $(TZ=America/Toronto date '+%H:%M:%S EST') $1: $BOX was in use or its lock busy for $WAITED s in total; nothing more is sent. Launch the chain again later: what is done stays"
    return 1
  fi
  [ $((LOCKMAX - WAITED)) -ge $nap ] || nap=$((LOCKMAX - WAITED))
  say "$1: the lane is in use or its lock is busy (75), $WAITED of $LOCKMAX s waited; again in $nap s"
  sleep $nap; WAITED=$((WAITED + nap))
  return 0
}
locked() {  # locked <log> <command...>: the command under the lane's lock; a busy lane (75) is tried again (lockwait)
  local log=$1 rc a0 left; shift
  while :; do
    a0=$(date +%s); left=$((LOCKMAX - WAITED)); [ $left -ge 20 ] || left=20
    $TTP lock --timeout $left $BOX -- "$@" > $log 2>&1; rc=$?
    [ $rc = 75 ] || break
    lockwait "${log##*/}" $(($(date +%s) - a0)) || exit 75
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
  local S=$D/stage a f
  mkdir -p $S/small/tasks || return 1
  if [ ! -s $S/tree-$K.COMMIT ] && [ -z "$DRY" ]; then
    rm -rf $S/tree-$K; mkdir -p $S/tree-$K || return 1
    nice -n 19 git -C $X archive $SHA $TREED | nice -n 19 tar -x -C $S/tree-$K || return 1
    (cd $S/tree-$K && find . -type f -print0 | sort -z | xargs -0 nice -n 19 sha256sum > ../tree-$K.sha256) || return 1
    echo $SHA > $S/tree-$K.COMMIT
  fi
  cp $HERE/job1700.sh $HERE/drive_flash1700.py $HERE/pack1700.sh $S/small/ || return 1
  if [ $BUILD != $LANEBUILD ]; then
    # the kernel sources of the build's commit: the whole of $KSRCD with its sha256 list (checked in the lane's
    # build-<key> by the staging), and the short list each job checks again before it opens the device: the files
    # of those paths that differ from the lane's build's commit, and the SDPA kernel header
    if [ ! -s $S/ksrc-$BUILD.COMMIT ] && [ -z "$DRY" ]; then
      rm -rf $S/ksrc-$BUILD; mkdir -p $S/ksrc-$BUILD || return 1
      nice -n 19 git -C $X archive $BUILD $KSRCD | nice -n 19 tar -x -C $S/ksrc-$BUILD || return 1
      (cd $S/ksrc-$BUILD && find . -type f -print0 | sort -z | xargs -0 nice -n 19 sha256sum > ../ksrc-$BUILD.sha256) || return 1
      echo $BUILD > $S/ksrc-$BUILD.COMMIT
    fi
    { git -C $X diff --name-only --diff-filter=AM $LANEBUILD $BUILD -- $KSRCD; echo $SDH; } | sort -u \
      | while IFS= read -r f; do
          git -C $X cat-file -e "$BUILD:$f" 2> /dev/null || continue
          printf '%s  %s\n' "$(git -C $X show "$BUILD:$f" | sha256sum | cut -c1-64)" "$f"
        done > $S/small/tasks/ksrc-$BUILD.sha256
    [ -s $S/small/tasks/ksrc-$BUILD.sha256 ] || return 1
  fi
  # T1588_BUILD=1 in every arm (as task 1656): a weight leaf that is missing is built, not refused
  for a in stock lofi-56 lofi-456 lofi-3456 lofi-last lr23 lr23-lofi-56 lr23-lofi-last blocks; do
    { echo "T1593_TREE=tree-$K"; echo "T1700_BUILD=$BUILD"
      [ $BUILD = $LANEBUILD ] || echo "T1700_KSRC=ksrc-$BUILD.sha256"
      case $a in lr23*) echo MINIMAX_H3_LOWRES_STEPS=1; echo MINIMAX_H3_LOWRES_SCALE=2/3 ;; esac
      case $a in
      lofi-56) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6 ;;
      lofi-456) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=4,5,6 ;;
      lofi-3456) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6 ;;
      lofi-last) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=6 ;;
      lr23-lofi-56) echo T1700_FORCE_LOFI=5,6 ;;
      lr23-lofi-last) echo T1700_FORCE_LOFI=6 ;;
      blocks) echo T1700_BLOCK_LOFI=$LOFI ;;
      esac
      echo T1588_BUILD=1; } > $S/small/tasks/$a-$K-$BUILD.env
  done
  (cd $S/small && sha256sum $SMALLF tasks/*-$K-$BUILD.env $([ $BUILD = $LANEBUILD ] || echo tasks/ksrc-$BUILD.sha256) > SHA256SUMS)
}
need=
for st in "$@"; do [ $st = pic ] || need=1; done
if [ -n "$need" ]; then
  prep || { say "CHAIN_FAIL stage: the local copy of commit $SHA (build $BUILD) failed"; exit 1; }
  if [ -n "$DRY" ]; then
    say "DRY: no tree made, nothing staged. The env files:"; (cd $D/stage/small/tasks && grep -H . *-$K-$BUILD.env)
    [ $BUILD = $LANEBUILD ] || { say "DRY: the kernel-source short list of build $BUILD (the whole of $KSRCD is checked at staging):"; cat $D/stage/small/tasks/ksrc-$BUILD.sha256; }
  elif [ ! -e $C/STAGED-$K-$BUILD ] || ! cmp -s $D/stage/small/SHA256SUMS $C/SMALL-$K-$BUILD.sums; then
    n=0
    until locked $C/stage1700.log timeout -s TERM 540 $SELF _stage $BOX $K $SHA $BUILD ${KSRC_FIX1700:-0} && grep -q '^STAGE_OK$' $C/stage1700.log; do
      grep -a '^KSRC-' $C/stage1700.log | cut -c1-600
      if grep -aqE '^KSRC-(DIFFER|NO-BUILD)' $C/stage1700.log; then say "CHAIN_FAIL stage: build-$BUILD on $BOX is not usable (see the KSRC line above; $C/stage1700.log)"; exit 1; fi
      n=$((n + 1)); [ $n -ge 3 ] && { say "CHAIN_FAIL stage: $(grep -a . $C/stage1700.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
      say "stage: not whole (try $n): $(grep -a . $C/stage1700.log | tail -n 1 | cut -c1-200)"; sleep 30
    done
    grep -aE '^(KSRC|kernel sources)' $C/stage1700.log | cut -c1-400
    touch $C/STAGED-$K-$BUILD; cp $D/stage/small/SHA256SUMS $C/SMALL-$K-$BUILD.sums
  fi
  [ -n "$DRY" ] || say "stage: $BOX has t1700/tree-$K = commit $SHA, the job files and t1700/tasks/*-$K-$BUILD.env$([ $BUILD = $LANEBUILD ] || echo "; build-$BUILD holds the kernel sources of its commit")"
fi

job() {  # job <stage> <tag> <label plan env>...: one locked job; 0 done, 6 an arm failed, 7 send again, 255 ssh lost
  local st=$1 tag=$2 rc a0 left w; shift 2
  $SSH -n $BOX "[ -e $T/READY ]" || { say "$tag: $BOX has no READY file (or did not answer): nothing sent"; return 91; }
  echo "$st sent $tag $BOX $(date +%s)" >> $C/state; echo $tag >> $C/tags1700
  while :; do
    a0=$(date +%s); : > $C/$tag.log
    $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      left=$((LOCKMAX - WAITED)); [ $left -ge 20 ] || left=20
      $TTP lock --timeout $left $BOX -- $SELF _job $BOX $tag "$@" > $C/$tag.log 2>&1; rc=$?
    elif [ $rc != 75 ]; then
      say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=90; break
    fi
    [ $rc = 75 ] || break
    # a try in which an arm did start is no waiting: only the time of a try that opened nothing counts
    w=$(($(date +%s) - a0)); grep -aqE 'job1700 .*: start ' $C/$tag.log && w=0
    lockwait $tag $w || { echo "$st end $tag rc=75" >> $C/state; exit 75; }
  done
  echo "$st end $tag rc=$rc" >> $C/state
  grep -aE 'job1700 .*(start|end|DONE|STOPPED|FAILED|REFUSED|arm )|chain1700 _job' $C/$tag.log 2> /dev/null | cut -c1-300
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
labelkey() {  # one label = one code state on one build: a label with clips of another is refused
  local f=$CC/label-$1.key
  if [ -s $f ]; then
    [ "$(cut -d' ' -f1,3 $f)" = "$TK $BUILD" ] || { say "label $1 has clips of another code state or build ($(cat $f)); now $TK $SHA $BUILD. Move $D/out/$1 and the lane's t1700/out/$1 away with $f, or launch with SHA1700=$(cut -d' ' -f2 $f) BUILD1700=$(cut -d' ' -f3 $f)"; return 1; }
  else echo "$TK $SHA $BUILD" > $f; fi
}
run_block() {  # run_block <stage> <plan> <max jobs> <label>...: 0 = every label is done or failed as an arm
  local st=$1 plan=$2 max=$3 i=0 rc l todo tag args soak=0; shift 3
  [ "${RETRY1700:-}" = 1 ] && rm -f $C/FAILED-$st
  while :; do
    notdone $plan "$@" || { say "$st: $BOX did not answer the done check"; return 1; }
    todo=
    for l in $TODO; do grep -qx -- $l $C/FAILED-$st 2> /dev/null || todo="$todo $l"; done
    [ -n "${todo// /}" ] || break
    if [ $i -ge $max ]; then
      [ $st = e2 ] || { say "$st: not done after $max jobs:$todo"; return 1; }
      # e2 alone (the second scene, a data read): the clips that are there are packed, fetched and read
      say "$st: not whole after $max jobs, labels with a timed clip missing:$todo; the second scene is a data read, so the stage goes on with the clips that are there"; break
    fi
    for l in $todo; do labelkey $l || return 1; done
    i=$((i + 1)); args=()
    for l in $todo; do args+=($l $plan $(armof $l)-$K-$BUILD.env); done
    tag=k1700$st$i-$(date +%H%M%S)
    job $st $tag "${args[@]}"; rc=$?
    bash $HERE/fetch1700.sh records "$@" >> $C/fetch.log 2>&1 || say "$st: records not all fetched ($C/fetch.log)"
    sed -n 's/.*chain1700 _job arm \([a-z0-9-]*\) r=6 .*/\1/p' $C/$tag.log 2> /dev/null >> $C/FAILED-$st
    case $rc in
    0|6|7|255) ;;
    76)  # the soak did not hand the box over: nothing was opened, so it is no device job; sent again, three times at most
      ! grep -aqE 'job1700 .*: start ' $C/$tag.log || { say "$st: the soak came back after an arm had started ($C/$tag.log): not sent again, the go has no job left"; return 1; }
      soak=$((soak + 1)); [ $soak -lt 3 ] || { say "$st: the soak did not hand $BOX over in $soak tries ($C/$tag.log)"; return 1; }
      i=$((i - 1)) ;;
    *) say "$st: job failed rc=$rc ($C/$tag.log)"; return 1 ;;
    esac
  done
  if [ -s $C/FAILED-$st ]; then
    say "$st: ARM FAILED, not sent again (RETRY1700=1 sends it again): $(sort -u $C/FAILED-$st | tr '\n' ' ')"; ARMFAIL="$ARMFAIL $st"
  fi
  return 0
}
packfetch() {  # packfetch <stage> <case> <seeds a,b,c> <label>...: pack under the lane's lock (CPU, nice 19), then fetch
  local st=$1 cs=$2 seeds=$3 n=0 l labels=; shift 3
  for l in "$@"; do [ -s $D/out/$l/results.jsonl ] && labels="$labels $l"; done
  [ -n "$labels" ] || { say "$st: no label with a record: nothing to pack"; return 1; }
  if [ -n "$INPLACE" ]; then  # the frames stay on the lane: no pack, the small files only
    FETCH1700_SMALL=1 bash $HERE/fetch1700.sh clips $cs $seeds $labels > $C/fetchclips-$st.log 2>&1 || say "$st: fetch not whole: $(grep -a FAILED $C/fetchclips-$st.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
    say "$st: clips and latent rows are in $D/out, the frames stay on $BOX ($labels )"; return 0
  fi
  # whole = the PACK_END line is there (rc=1 with it: a clip was missing, the rest is packed)
  until { locked $C/pack-$st.log timeout -s TERM 560 $SSH -n $BOX "timeout -s TERM 520 nice -n 19 ionice -c3 bash $Q/pack1700.sh $cs $seeds $labels"; grep -q '^PACK_END' $C/pack-$st.log; }; do
    n=$((n + 1)); [ $n -ge 4 ] && { say "$st: pack not whole after $n tries: $(grep -a . $C/pack-$st.log | tail -n 1 | cut -c1-200)"; return 1; }
  done
  grep -q '^PACK_END rc=0' $C/pack-$st.log || say "$st: pack left clips out (a failed arm has none): $(grep -ac '^pack: ' $C/pack-$st.log) lines in $C/pack-$st.log"
  bash $HERE/fetch1700.sh clips $cs $seeds $labels > $C/fetchclips-$st.log 2>&1 || say "$st: fetch not whole: $(grep -a FAILED $C/fetchclips-$st.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
  say "$st: clips, latent rows and frames are in $D/out ($labels )"
}
clipstage() {  # clipstage <stage> <case> <seeds "a b c"> <labels to run "x y"> <table line "B=.. NAME=..">
  # a stage sends one job unless MAXJOBS1700 says more
  local st=$1 cs=$2 seeds=$3 run=$4 line=$5 s plan max=${MAXJOBS1700:-1}
  set -- $seeds; plan=w$cs-s$1
  for s in $seeds; do plan=$plan,$cs-s$s; done
  if [ -n "$DRY" ]; then
    say "DRY $st on $BOX: one job under one lock, arms in this order (at most $max jobs until every timed clip is there):"
    for s in $run; do echo "    $Q/job1700.sh flash <tag>-$(armof $s) <s left of 570> $s $plan $(armof $s)-$K-$BUILD.env"; done
    echo "    then: pack1700.sh $cs ${seeds// /,} $run; fetch; post1700.sh $st with the line: $cs $line"
    echo "$cs $line" > $C/LABELS-$st; echo "$seeds" > $C/SEEDS-$st; return 0  # under the scratch root: `pic` reads them
  fi
  run_block $st $plan $max $run || return 1
  echo "$cs $line" > $C/LABELS-$st; echo "$seeds" > $C/SEEDS-$st
  packfetch $st $cs ${seeds// /,} $run
  bash $HERE/post1700.sh $st > $C/post-$st.log 2>&1; say "post $st rc=$?: $D/post/SEC-$st.txt"
}
stockeq() {  # stockeq <stage j1|e1>: after it, this task's stock against task 1693's stock per seed (stockeq1700.py); 0 only when equal
  local st=$1 o=$D/post/STOCK-EQ.txt ref=${REF1700:-/home/smarton/fasth3/data/t1693/out/fl1693a-stock} rc
  STOCKEQ=
  if [ -n "$DRY" ] && ! ls $D/out/fl1700a-stock/fl1700a-stock-$CA-s*.json > /dev/null 2>&1; then
    say "DRY $st: no record under $D/out/fl1700a-stock, so the stock compare is only named: stockeq1700.py $D/out/fl1700a-stock fl1700a-stock $CA $ref ${ref##*/} > $o"; return 0
  fi
  python3 -I $HERE/stockeq1700.py $D/out/fl1700a-stock fl1700a-stock $CA $ref ${ref##*/} > $o 2>&1 < /dev/null; rc=$?
  STOCKEQ=$(head -n 1 $o)
  say "$st: this stock against task 1693's stock: $STOCKEQ ($o)"
  grep -aE '^s[0-9]+ (latent|frames|audio|MISSING|REF-CONFLICT|NO-REFERENCE)' $o | cut -c1-220
  [ $rc = 0 ] && [ "$STOCKEQ" = STOCK_EQUAL ]
}
stockgate() {  # j2, j3: not after a stock compare that did not come out equal
  local o=$D/post/STOCK-EQ.txt v
  [ -s $o ] || { say "$1: $o is not there yet (stage j1 or e1 writes it); the stage runs"; return 0; }
  v=$(head -n 1 $o)
  [ "$v" = STOCK_EQUAL ] && return 0
  case $v in STOCK_DIFFERENT) v="stock-differs: $o says $v" ;; *) v="stock-missing: $o says $v" ;; esac
  say "CHAIN_FAIL $v, so stage $1 is not run (stage j1 or e1 writes the file again)"; return 1
}
blockstage() {  # blockstage <stage>: the seconds job. One process of the blocks arm; its label is run once.
  local st=$1 label=${LABEL1700S:-fl1700s-blocks} letters=${PLAN1700S:-A C E F A C E F} x plan= first=1 i=0 rc out tag soak=0 max=${MAXJOBS1700:-1}
  [[ $label =~ ^fl1700[a-z]-blocks$ ]] || { say "$st: LABEL1700S is fl1700<letter>-blocks, not '$label'"; return 1; }
  for x in $letters; do
    case $x in A|B|C|D|E|F) ;; *) say "$st: PLAN1700S is block letters A to F with blanks between, not '$x'"; return 1 ;; esac
    plan="$plan${plan:+,}b$x"
    if [ -n "$first" ]; then plan="$plan,w$CA-s44"; first=; fi
    plan="$plan,$CA-s44,$CA-s42,$CA-s43"
  done
  [ -n "$plan" ] || { say "$st: PLAN1700S names no block"; return 1; }
  if [ -n "$DRY" ]; then
    say "DRY $st on $BOX: one job under one lock, one process (at most $max jobs; a label with timed clips is not run again):"
    echo "    $Q/job1700.sh flash <tag>-blocks <s left of 570> $label $plan blocks-$K-$BUILD.env"
    echo "    blocks in order: $letters; the LoFi forwards of blocks C and D: $LOFI; of E: 4,5,6; of F: 3,4,5,6"
    echo "    then: fetch1700.sh blocks $label; post1700.sh $st $label, which writes $D/post/SEC-$label.txt"
    echo "$CA $label" > $C/BLOCKS-$label; return 0  # under the scratch root
  fi
  labelkey $label || return 1
  [ "${RETRY1700:-}" = 1 ] && rm -f $C/FAILED-$st
  while :; do
    # read only: timed clips of a blocks run on the lane mean the label is done (job1700.sh would open nothing)
    out=$($SSH -n $BOX "ls $Q/out/$label/$label-[a-f][0-9]*-mos-*.mp4 2> /dev/null | grep -c .; echo CHECKED") || { say "$st: $BOX did not answer the done check"; return 1; }
    case $out in *CHECKED) ;; *) say "$st: $BOX did not answer the done check"; return 1 ;; esac
    [ "$(echo "$out" | head -n 1)" = 0 ] || break
    ! grep -qx -- $label $C/FAILED-$st 2> /dev/null || break
    [ $i -lt $max ] || { say "$st: $label has no timed clip after $max jobs"; return 1; }
    i=$((i + 1)); tag=k1700$st$i-$(date +%H%M%S)
    job $st $tag $label $plan blocks-$K-$BUILD.env; rc=$?
    bash $HERE/fetch1700.sh records $label >> $C/fetch.log 2>&1 || say "$st: records not all fetched ($C/fetch.log)"
    sed -n 's/.*chain1700 _job arm \([a-z0-9-]*\) r=6 .*/\1/p' $C/$tag.log 2> /dev/null >> $C/FAILED-$st
    case $rc in
    0|6|7|255) ;;
    76)  # the soak did not hand the box over: nothing was opened, so it is no device job; sent again, three times at most
      ! grep -aqE 'job1700 .*: start ' $C/$tag.log || { say "$st: the soak came back after the arm had started ($C/$tag.log): not sent again"; return 1; }
      soak=$((soak + 1)); [ $soak -lt 3 ] || { say "$st: the soak did not hand $BOX over in $soak tries ($C/$tag.log)"; return 1; }
      i=$((i - 1)) ;;
    *) say "$st: job failed rc=$rc ($C/$tag.log)"; return 1 ;;
    esac
  done
  if grep -qx -- $label $C/FAILED-$st 2> /dev/null; then
    say "$st: ARM FAILED, not sent again (RETRY1700=1 sends it again): $label"; ARMFAIL="$ARMFAIL $st"
  fi
  echo "$CA $label" > $C/BLOCKS-$label
  bash $HERE/fetch1700.sh blocks $label > $C/fetchblocks-$label.log 2>&1 || say "$st: fetch not whole: $(grep -a FAILED $C/fetchblocks-$label.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
  bash $HERE/post1700.sh $st $label > $C/post-$st-$label.log 2>&1; say "post $st rc=$?: $D/post/SEC-$label.txt"
}
rule() {  # rule <arm> <base> <stage>: the table's seed reads against ALLOW-rule.json (cell tx10). A seed decides, never a mean.
  local q=$D/post/QUAL-$1-vs-$2.txt o=$D/post/RULE-$1-vs-$2.txt
  [ "${3:-}" != e2 ] || { say "pic: $1 against $2 is the second scene (stage e2), a data read that decides nothing: no read against the rule is written"; return 0; }
  [ -s $q ] || { say "pic: no table $q, so no read against the rule"; return 0; }
  python3 -I $HERE/scatter1700.py --allow $HERE/ALLOW-rule.json $q > $o 2>&1 < /dev/null
  say "pic: $o: $(grep -a '^OVER the allowance' $o | tail -n 1 | cut -c1-100) (the seed reads decide, the mean column decides nothing; the flicker row also needs the eye read of the x8 difference video)"
}
pic() {  # the picture rows of every pair of the stages done on this lane (rows1700.sh), then each table against the rule
  local f cs line base x arm s seeds seen=" " rc n stg sl
  [ -e $HERE/rows1700.sh ] || { say "pic: $HERE/rows1700.sh is not there: no picture rows made"; return 0; }
  for f in $C/LABELS-*; do
    [ -s $f ] || continue
    read -r cs line < $f; base=; stg=${f##*/LABELS-}
    sl=$(cat $C/SEEDS-$stg 2> /dev/null); sl=${sl:-44 42 43}  # the stage's seeds (a stage of an older launch: all three)
    for x in $line; do
      [ -n "$base" ] || { base=${x#*=}; continue; }
      arm=${x#*=}
      case $seen in *" $arm:$base "*) continue ;; esac
      seen="$seen$arm:$base "
      seeds=
      for s in $sl; do  # the seeds both arms have frames of (a dry run names all of the stage's)
        [ -z "$DRY" ] || { seeds="$seeds $s"; continue; }
        if [ -n "$INPLACE" ]; then  # the frames are on the lane (rows1700.sh checks them there): the seeds with both records here
          [ -s $D/out/$arm/$arm-$cs-s$s.json ] && [ -s $D/out/$base/$base-$cs-s$s.json ] && seeds="$seeds $s"; continue
        fi
        [ -s $D/out/$arm/frames/$arm-$cs-s$s.yuv ] && [ -s $D/out/$base/frames/$base-$cs-s$s.yuv ] && seeds="$seeds $s"
      done
      [ -n "$seeds" ] || { say "pic: $arm and $base share no seed with frames on this host: skipped"; continue; }
      [ -z "$DRY" ] || { say "DRY pic: ${INPLACE:+ROWS1700_LANE=$BOX }T1700_SEEDS=\"${seeds# }\" rows1700.sh $arm $base $cs"; continue; }
      if [ -n "$INPLACE" ]; then
        rc=7; n=0
        while [ $rc = 7 ] && [ $n -lt 6 ]; do
          n=$((n + 1)); ROWS1700_LANE=$BOX T1700_SEEDS="${seeds# }" bash $HERE/rows1700.sh $arm $base $cs >> $C/rows-$arm.log 2>&1 < /dev/null; rc=$?
        done
        say "pic: in place on $BOX, rows1700.sh $arm $base $cs (seeds${seeds}) rc=$rc after $n runs ($C/rows-$arm.log)"; rule $arm $base $stg; continue
      fi
      T1700_SEEDS="${seeds# }" bash $HERE/rows1700.sh $arm $base $cs > $C/rows-$arm.log 2>&1 < /dev/null
      say "pic: rows1700.sh $arm $base $cs (seeds${seeds}) rc=$? ($C/rows-$arm.log)"; rule $arm $base $stg
    done
  done
}
ARMFAIL=; STOCKEQ=
for st in "$@"; do
  case $st in j2|j3) stockgate $st || exit 1 ;; esac
  case $st in
  j1) clipstage j1 $CA "44 42 43" "fl1700a-stock fl1700a-lofi-56" "B=fl1700a-stock LOFI56=fl1700a-lofi-56" ;;
  # the base of every picture pair and seconds table is j1's stock: the same code state, the same lane
  j2) clipstage j2 $CA "44 42 43" "fl1700b-lr23 fl1700b-lr23-lofi-56" "B=fl1700a-stock LR23=fl1700b-lr23 LR23LOFI56=fl1700b-lr23-lofi-56" ;;
  j3) clipstage j3 $CA "44 42 43" "fl1700c-lofi-last fl1700c-lr23-lofi-last" "B=fl1700a-stock LOFI6=fl1700c-lofi-last LR23LOFI6=fl1700c-lr23-lofi-last" ;;
  # task 1700's own stages: e1 = stock, arm E (forwards 4,5,6) and arm F (3,4,5,6); e2 = the second scene, a data read
  e1) clipstage e1 $CA "44 42 43" "fl1700a-stock fl1700a-lofi-456 fl1700a-lofi-3456" "B=fl1700a-stock LOFI456=fl1700a-lofi-456 LOFI3456=fl1700a-lofi-3456" ;;
  e2) clipstage e2 $CB "${SEEDS1700B:-44 42}" "fl1700d-stock fl1700d-lofi-56 fl1700d-lofi-456 fl1700d-lofi-3456" "B=fl1700d-stock LOFI56=fl1700d-lofi-56 LOFI456=fl1700d-lofi-456 LOFI3456=fl1700d-lofi-3456" ;;
  s1) blockstage s1 ;;
  pic) pic ;;
  esac || { say "CHAIN_FAIL stage $st on $BOX"; exit 1; }
  if { [ $st = j1 ] || [ $st = e1 ]; } && ! stockeq $st; then
    case $STOCKEQ in STOCK_DIFFERENT) w=stock-differs ;; *) w=stock-missing ;; esac
    say "CHAIN_FAIL $w: ${STOCKEQ:-no verdict}: this task's stock clips are not shown equal to task 1693's ($D/post/STOCK-EQ.txt); no later stage runs"; exit 1
  fi
  say "stage $st: done"
done
if [ -n "$ARMFAIL" ]; then say "CHAIN_DONE $* on $BOX, but an arm FAILED in:$ARMFAIL"; exit 6; fi
say "CHAIN_DONE $* on $BOX"
