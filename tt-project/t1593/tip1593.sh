#!/bin/bash
# t1593 tip chain, blx04 side: a build of the ltx-rt tip's key on yyz2-c21u08, the tip's tree, the import check, one
# Flash check clip at the tip under `ttp lock yyz2-c21u08` (the proof request and seed), then the builds block of the
# READY file. Route: the copy of blx04's finished build of the same key (fasth3-build's folder, read only here; the
# route the proof clip proved byte-equal), and if that build fails or its copy does not import, the compile on the box
# (build1593.sh: nice 19, idle io, 8 jobs on CPUs 32-39, with its own ledger entry).
# Exit 0: READY amended. 8: the tip clip rendered and its bytes differ from the proof clip's (a worker judges; READY
# keeps its interim block). Anything else: failed, the say line names the step.
# Usage: ttp detach tip1593 --idle-ok "waits on a build and on yyz2-c21u08 jobs" -- tt-project/t1593/tip1593.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1593
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
C=a29b7b89691c78f625dd18c3b71074ef6ae9e077; K=${C:0:12}; TIP=b3c81d4fdda52ec29f97bebd3bb3917bc2047051
B0=/home/smarton/fasth3/data/builds/$K; TL=flashon-c21t; ENVF=t1593-tip.env
PROOF=$D/out/flashon-c21/flashon-c21-$CLIP.json
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M EST'; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1593.sh flash "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out/$TL
[ -s $D/READY.base ] && [ -s $PROOF ] || { say "TIP_FAIL: no $D/READY.base or no proof record"; exit 3; }
[ "$($P/harness/bin/fasth3-build --key $TIP | awk 'END {print $1}')" = $K ] || { say "TIP_FAIL: the tip $TIP does not have the build key $K"; exit 3; }

copy() {  # blx04's finished build of the key, sent as stage1593.sh build sends the first one
  local i
  for i in $(seq 240); do flock -n $B0.lock true && break; sleep 30; done   # 2 h at most
  flock -n $B0.lock true || { say "copy: blx04's build of $K still runs after 2 h"; return 1; }
  [ -e $B0/.fh-build-ok ] && [ -s $B0/ttnn/ttnn/_ttnn.so ] && [ "$(git -C $B0 rev-parse HEAD)" = $C ] || { say "copy: blx04's build of $K did not end well or is not at $C"; return 1; }
  say "copy: blx04's build of $K is finished; the send starts"
  nice -n 19 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' --exclude=/.fh-build-ok \
    $B0/ $BOX:$T/build-$K/ > $D/chain/tip-copy.log 2>&1 || { say "copy: rsync failed: $(tail -n 1 $D/chain/tip-copy.log | cut -c1-200)"; return 1; }
  $SSH $BOX "cd $T/build-$K && test -s ttnn/ttnn/_ttnn.so && test -s build_Release/lib/libtt_metal.so && test -s build_Release/lib/_ttnncpp.so \
    && echo '$C copied from blx04 (its build of key $K, made by fasth3-build at nice 19), sent $(now)' > $T/DONE-build-$K.new \
    && mv $T/DONE-build-$K.new $T/DONE-build-$K && du -sh . | cut -f1" || { say "copy: the build on the box is not whole"; return 1; }
}

compile() {  # the build on the box itself, with its ledger entry (it holds 8 CPUs for up to 150 min)
  local s i
  s=$($SSH $BOX "$T/bin/build1593.sh start $C $K" 2>&1); say "compile: $s"
  case $s in BUILD_DONE*) return 0 ;; BUILD_STARTED*|BUILD_RUNNING*) ;; *) return 1 ;; esac
  $P/harness/bin/ttp machines change add $BOX "task 1593: tt-metal build of ltx-rt ${C:0:12} compiling in $T/build-$K at nice 19, idle io class, 8 jobs on CPUs 32-39 (no device, no sudo); it ends by itself within 150 min" \
    --undo "ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX $T/bin/build1593.sh stop $K" \
    --until-probe "ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX 'flock -n $T/jobs/build-$K/lock true'" > $D/chain/tip-ledger.log 2>&1 || say "compile: the ledger entry was not written: $(tail -n 1 $D/chain/tip-ledger.log | cut -c1-200)"
  for i in $(seq 175); do
    sleep 60
    s=$($SSH $BOX "$T/bin/build1593.sh status $K" 2> /dev/null) || continue
    case $s in BUILD_DONE*) say "compile: $s"; return 0 ;; BUILD_FAILED*|BUILD_NONE*) say "compile: $s"; return 1 ;; esac
  done
  say "compile: not ended after 175 min: $s"; return 1
}

check() {  # the tip's tree beside the build, then the import check (CPU only, the chips hidden)
  $P/t1593/stage1593.sh tree $TIP $K > $D/chain/tip-tree.log 2>&1 || { say "check: the tree did not reach the box: $(tail -n 1 $D/chain/tip-tree.log | cut -c1-200)"; return 1; }
  $SSH $BOX "$T/bin/build1593.sh check $K tree-${TIP:0:12}" > $D/chain/tip-check.log 2>&1
  grep -aq IMPORT_OK $D/chain/tip-check.log || { say "check: the import failed: $(tail -n 2 $D/chain/tip-check.log | tr '\n' ' ' | cut -c1-300)"; return 1; }
  say "check: $(grep -a IMPORT_OK $D/chain/tip-check.log | cut -c1-160)"
}

aside() {  # a build that is not whole or does not import leaves its name (the folder stays under tmp/ for a read)
  $SSH $BOX "cd $T && rm -f DONE-build-$K DONE-check-$K && if [ -e build-$K ]; then mv build-$K tmp/build-$K.bad-\$(date +%s); fi"
}

# 1. the build and its check: the one already on the box, else the copy, else the compile
S=$($SSH $BOX "$T/bin/build1593.sh status $K") || { say "TIP_FAIL: no ssh to $BOX"; exit 3; }
say "build on the box: $S"
ok=
case $S in
  BUILD_DONE*) check && ok=1 ;;
  BUILD_RUNNING*) compile && check && ok=1 ;;
esac
if [ -z "$ok" ]; then
  case $S in BUILD_NONE*|BUILD_FAILED*|BUILD_DONE*) aside ;; esac
  case $S in BUILD_NONE*|BUILD_DONE*) copy && check && ok=1 ;; esac
  if [ -z "$ok" ]; then
    case $S in BUILD_RUNNING*) ;; *) aside; compile && check && ok=1 ;; esac
  fi
fi
[ -n "$ok" ] || { say "TIP_FAIL: no build of $K that imports on $BOX"; exit 4; }
MARK=$($SSH $BOX "head -c 300 $T/DONE-build-$K") || MARK=unread
case $MARK in *"copied from blx04"*) ROUTE="copied from blx04's finished build of that key (made there by fasth3-build at nice 19), not compiled on this box" ;;
  *"compiled on"*) ROUTE="compiled on this box at nice 19 with 8 jobs" ;; *) say "TIP_FAIL: the build's marker is unread: $MARK"; exit 4 ;; esac
say "build in: $MARK"

job() {  # job <tag> <label> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1593/tip1593.sh _job $tag 570 $1 $PLAN "${@:2}" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "c21-$tag" "yyz2-c21u08 job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

run() {  # run <tag prefix> <most jobs> <label> [env file]: sends the job again while it stops on time
  local pre=$1 most=$2 i=0 rc; shift 2
  $SSH $BOX "test -e $T/out/$1/done" && { say "$1: done already"; return 0; }
  while :; do
    i=$((i + 1)); job $pre$i-$(date +%H%M%S) "$@"; rc=$?
    [ $rc = 0 ] && return 0
    { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt $most ] && continue
    say "TIP_FAIL $1: job $i of at most $most ended rc=$rc"; return 1
  done
}

# 2. the check clip at the tip (the kernels of a new build compile cold: a first job may stop on time)
run t 6 $TL $ENVF || exit 5

# 3. its record beside this box's proof clip of ba296b215de6
scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$TL/$TL-$CLIP.json $D/out/$TL/ || { say "TIP_FAIL: no record of $TL"; exit 6; }
python3 -I $P/t1593/cmp1593.py $D/out/$TL/$TL-$CLIP.json $PROOF > $D/CMP-tip.txt || { say "TIP_FAIL: no compare rows"; exit 6; }
grep -a '^CMP ' $D/CMP-tip.txt | cut -c1-300

# 4. the builds block of READY, only when the bytes are equal
python3 -I - $D/CMP-tip.txt "$(now)" "$ROUTE" $K ${TIP:0:12} > $D/READY.block 3> $D/TIP.note <<'PY' || { say "TIP_DIFFER or no text: the tip clip against the proof clip is in $D/CMP-tip.txt; READY keeps its interim block"; exit 8; }
import json, os, sys
cmp_, rows = None, []
for l in open(sys.argv[1]):
    if l.startswith("CMP "):
        cmp_ = json.loads(l[4:])
    elif l.startswith("ROW "):
        rows.append(json.loads(l[4:]))
tip, proof = rows
if not (cmp_ and all(cmp_["equal"].values())):
    sys.exit(8)
when, route, key, tip12 = sys.argv[2:6]
def secs(r):
    return ("encoder %s s, denoise %s s (%s s a forward), VAE decode %s s, the call %s s, at a 1-minute host load of %s"
            % (r["encoder_s"], r["denoise_s"], r["forward_s"], r["vae_s"], r["call_s"], r["load1"]))
again = ""
if tip["load1"] is None or tip["load1"] > 16:
    again = " The load was over 16 (or unread): this seconds row is to be taken again."
sys.stdout.write(
    "builds on this box (written %s):\n"
    "  build-f1d42f712847: ltx-rt ba296b215de6, copied from blx04; job1593.sh uses it by default. The ltx-rt tip changes C++ in "
    "ttnn's ring joint SDPA op: a Flash 15 s first + last job on this older build sets MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0 "
    "(a line in its tasks/ file).\n"
    "  build-%s: ltx-rt %s (that C++ change; it serves the tip %s), %s. A job at the tip puts two lines in its tasks/ file: "
    "T1593_TREE=tree-%s and T1593_BUILD=build-%s (tasks/t1593-tip.env has just these). Another commit that build serves "
    "(`tt-project/harness/bin/fasth3-build --key <commit>` prints %s): on blx04 `tt-project/t1593/stage1593.sh tree <commit> %s`, "
    "then T1593_TREE=tree-<its first 12 hex> beside the same T1593_BUILD line.\n"
    "  tip check clip (job %s, tree %s, the proof clip's request and seed): noise, latent (sha256 %s), frames (%s) and audio "
    "all equal, byte for byte, to this box's proof clip of ba296b215de6. Seconds: %s.%s\n"
    % (when, key, key, tip12, route, tip12, key, key, key, tip["job"], tip["tree"], cmp_["box_latent"], cmp_["box_frames"],
       secs(tip), again))
os.write(3, ("READY: yyz2-c21u08 now also has a build for the ltx-rt tip: build-%s (ltx-rt %s, serves the tip %s), %s. "
             "The tip check clip (Flash 10 s 1344x768 first + last, seed 44, job %s) equals this box's proof clip of "
             "ba296b215de6 byte for byte (noise, latent, frames, audio). ROWS at the tip: %s.%s A job at the tip puts "
             "T1593_TREE=tree-%s and T1593_BUILD=build-%s in its tasks/ file; the READY file on the box says the rest. "
             "[Authored by AI]"
             % (key, key, tip12, route, tip["job"], secs(tip), again, tip12, key)).encode())
PY
cat $D/READY.base $D/READY.block > $D/READY.new && mv $D/READY.new $D/READY
scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX "mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16" || { say "TIP_FAIL: the READY file did not reach the box (it is $D/READY here)"; exit 7; }
$P/harness/bin/ttp note "$(cat $D/TIP.note)" > /dev/null 2>&1 || say "the note was not posted: post it from $D/TIP.note"
$P/harness/bin/ttp progress report result --key c21-tip "yyz2-c21u08: build-$K for the ltx-rt tip is in ($ROUTE); the tip check clip equals the proof clip byte for byte" > /dev/null 2>&1 || true
say "TIP_DONE $(sha256sum $D/READY | cut -c1-16)"
