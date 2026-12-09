#!/bin/bash
# t1597 chain, blx04 side. Waits for the set-up markers on f201, reads the chip count under the box lock (read only,
# sysfs; under 32 it sends no device job and tells Quad once), then sends the leaf-build jobs and the proof job, each
# as its own broker job (tt-device-mcp run-bg, preemptable, 600 s) under `ttp lock f201` (the lock Quad's tray test
# shares) after `ttp occupancy f201 --step test`, then sets the proof clip's record beside its blx04 twin in
# $ROWS with the box's 1-minute load at each job's start and end. It judges nothing and writes no READY file.
# A relaunched chain adopts or replays the jobs its state file names (chainlib); after a fix, T1597_GEN=<letter>
# gives the jobs new tags.
# Usage: ttp detach chain1597 --idle-ok "waits on the f201 broker" -- tt-project/t1597/chain1597.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201
D=/home/smarton/fasth3/data/t1597
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
BL=${T1597_BL:-flashon-f201b}; PL=${T1597_PL:-flashon-f201}   # the label whose jobs build the leaves, and the proof label (no build switch)
PL2=${T1597_PL2:-flashon-f201r}   # the proof clip a second time, a job of its own (update of 04:03 EST 12-09: READY needs both equal)
GEN=${T1597_GEN:-}
# another tree or build as the proof (the tip check): its own labels, tasks files and rows file
ROWS=${T1597_ROWS:-$D/ROWS.txt}; BENV=${T1597_BENV:-build.env}; PENV=${T1597_PENV:-}
TWIN=${T1597_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$CLIP.json}
SRC=${T1597_SETUP_RC:-$P/state/runs/6035/resetup1597.rc}
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
ob() { $P/harness/bin/ttp obligation progress o634 "$(TZ=America/Toronto date '+%H:%M EST') $*" > /dev/null 2>&1 || true; }
OBT=$(date +%s)
ask_route() {  # once: the serving worker holds the broker and no route is on file; sulphur is told before any job
  [ -e $D/chain/route-asked ] && return 0
  : > $D/chain/route-asked
  $P/harness/bin/ttp note --to sulphur "$(cat $P/t1597/note-sulphur-route.txt)" > $D/chain/route-asked 2>&1
  say "note to sulphur (the route beside its serving worker): rc=$? $(grep -aoE '[0-9a-f]{16}' $D/chain/route-asked | head -n 1)"
}

if [ "${1:-}" = _job ]; then
  # inside the lock: one broker job, submitted and waited for through chainlib (the lock is kept until it has ended)
  shift; tag=$1; label=$2; more=${3:-}
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$D/chain/chain1597.state; CHAIN_LOG=$D/chain/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  # users and Quad's run first (message id 4386): a new job is sent only while the gate says GO, read inside the lock;
  # a job already on record for this tag is adopted and never gated
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$T/bin/job1597.sh flash $tag 570 $label $PLAN $more'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1597 |T1205 |T1597 |leaf built|CHIPS|Error|Traceback' | tail -n 30 | cut -c1-240; echo RESULT \$(cat $T/jobs/$tag/result 2> /dev/null || echo none)") || exit 255
  echo "$out"
  case $(echo "$out" | grep -a '^RESULT ' | tail -n 1) in
    "RESULT DONE"*) exit 0 ;;
    "RESULT STOPPED"*) exit 7 ;;
    "RESULT REFUSED busy"*) exit 76 ;;
    "RESULT REFUSED chips"*) exit 9 ;;
    "RESULT REFUSED"*) exit 3 ;;
    "RESULT FAILED"*) exit 6 ;;
    *) exit 8 ;;
  esac
fi
mkdir -p $D/chain $D/out

# 1. the set-up markers the job needs (the copies and the weights fetch run beside this chain); at most 4 h
NEED="DONE-small DONE-tree DONE-build DONE-venv DONE-check DONE-flash DONE-base DONE-transformer"; last=
for i in $(seq 240); do
  M=$($SSH $BOX "cd $T && ls $NEED 2> /dev/null | wc -l" 2> /dev/null) || M=no-ssh
  [ "$M" = 8 ] && break
  [ "$M" = "$last" ] || say "set-up markers: $M of 8"
  [ $(($(date +%s) - OBT)) -ge 5400 ] && { OBT=$(date +%s); ob "f201 lane: set-up markers $M of 8 on the box, no device job yet"; }
  last=$M
  if [ "$M" != no-ssh ] && [ -e $SRC ] && [ "$(head -c 8 $SRC | tr -dc 0-9)" != 0 ]; then
    say "CHAIN_FAIL set-up: it ended rc=$(head -c 8 $SRC | tr -dc 0-9) with $M of 8 markers"; exit 3
  fi
  [ $i = 240 ] && { say "CHAIN_FAIL set-up markers: $M of 8 after 4 h"; exit 3; }
  sleep 60
done
say "set-up markers: 8 of 8"
ob "f201 lane: the 8 set-up markers a job needs are on the box (tree, build copy, venv, import check, Flash, base H3, transformer)"

# 1b. the first device step: a read-only chip read under the lock (it opens no chip). Under 32 on two reads: no
# device is opened, one note to Quad (Quad repairs the box, never we), a read every 2 minutes, at most 5 hours.
# Quad's run first: no lock is asked for and no chip is read while its tray test or another task's hold has the box
Q0=$(date +%s); gl=
while :; do
  g=$($P/t1597/gate1597.sh check)
  case $g in
  *"Quad's"*|*"another task holds"*|*"could not be read"*|*"no status read"*)
    [ "$g" = "$gl" ] || { say "set-up done, waiting with no lock asked for: $g; a read every 2 min"; OBT=$(date +%s); ob "f201 lane: set-up done, no device job yet: $g"; }
    gl=$g
    [ $(($(date +%s) - OBT)) -ge 5400 ] && { OBT=$(date +%s); ob "f201 lane: set-up done, still no device job: $g"; }
    [ $(($(date +%s) - Q0)) -ge ${T1597_GATE_MAX:-14400} ] && { say "CHAIN_HELD chips: the gate held every read for ${T1597_GATE_MAX:-14400} s, no lock asked for, no job sent: $g"; exit 10; }
    sleep 120 ;;
  *) break ;;
  esac
done
W0=$(date +%s); last=; low=0
while :; do
  $P/harness/bin/ttp lock --timeout 1500 $BOX -- $SSH $BOX $T/bin/job1597.sh chips > $D/chain/chips.log 2>&1; rc=$?
  line=$(grep -a CHIPS $D/chain/chips.log | tail -n 1 | cut -c1-220); key="$rc ${line%%, load*}"
  [ "$key" = "$last" ] || say "chips rc=$rc: ${line:-$(tail -n 1 $D/chain/chips.log | cut -c1-160)}"
  last=$key; now=$(date +%s)
  [ $rc = 0 ] && break
  if [ $rc = 9 ]; then
    low=$((low + 1))
    echo "CPU_ONLY f201 at $(TZ=America/Toronto date '+%H:%M EST'): no device job, chip read rc=9: $line" > $ROWS
    if [ $low -ge 2 ] && [ ! -e $D/chain/quad-noted ]; then
      : > $D/chain/quad-noted
      $P/harness/bin/ttp note --to Quad "f201 (om-f2-gbh01) reads under 32 chips, so FastH3 sends it no device job and resets nothing; is a repair or a reset of yours under way? Our read at $(TZ=America/Toronto date '+%H:%M EST'), from sysfs only, under the f201 lock, twice 2 minutes apart: ${line#* EST: } FastH3 task 1597 reads again every 2 minutes and starts by itself once 32 read. [Authored by AI]" > $D/chain/quad-note.log 2>&1
      say "note to Quad: rc=$?"
    fi
  else
    low=0
  fi
  [ $((now - W0)) -ge 18000 ] && { say "CHAIN_STOP chips: no device job after 5 h (last rc=$rc)"; exit 6; }
  sleep 120
done
rm -f $ROWS

job() {  # job <tag> <label> [env file under tasks/]: 0 done, 7 stopped on time, 8 no verdict, 76 box busy, 255 ssh lost
  local tag=$1 rc n=0 g glast= g0=; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      # the gate is read before the lock is asked for (no lock request while Quad's run or a user has the box) and
      # again inside it; a job already on record is adopted without it
      if awk -F'\t' -v k="$tag" '$1 == k { f = 1 } END { exit !f }' $D/chain/chain1597.state 2> /dev/null || g=$($P/t1597/gate1597.sh check); then
        $P/harness/bin/ttp lock --timeout 1500 $BOX -- $P/t1597/chain1597.sh _job $tag "$@" > $D/chain/$tag.log 2>&1; rc=$?
      else
        echo "GATE $g" > $D/chain/$tag.log; rc=77
      fi
      if [ $rc = 77 ]; then   # the gate held it (Quad's run, a user job, a queue, the serving worker): nothing was sent
        g=$(grep -a '^GATE ' $D/chain/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || { say "$tag: no job sent: $g; a read every 2 min"; OBT=$(date +%s); ob "f201 lane: job $tag held by the gate, nothing sent: $g"; }
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - OBT)) -ge 5400 ] && { OBT=$(date +%s); ob "f201 lane: job $tag still held by the gate, nothing sent: $g"; }
        case $g in *"no route"*) ask_route ;; esac
        [ $(($(date +%s) - g0)) -ge ${T1597_GATE_MAX:-14400} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $D/chain/$tag.occ | cut -c1-160); again in 1 min"; rc=75
    fi
    n=$((n + 1)); [ $n -ge 16 ] && break
    sleep 60
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "f201-$tag" "f201 job $tag rc=$rc: $(grep -a . $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

run() {  # run <tag prefix> <most jobs> <label> [env file]: sends the job again, under a new tag, while it stops on time
  local pre=$1 most=$2 i=0 rc=0 again odd=0; shift 2
  $SSH $BOX "test -e $T/out/$1/done" && { say "$1: done already"; return 0; }
  while [ $i -lt $most ]; do
    i=$((i + 1)); again=0
    while :; do
      job $pre$i$GEN "$@"; rc=$?
      [ $rc = 255 ] && [ $again -lt 3 ] || break
      again=$((again + 1)); say "$pre$i$GEN: ssh lost; the same tag again in 2 min (its job is adopted from the state file)"; sleep 120
    done
    case $rc in
      0) return 0 ;;
      7) odd=0 ;;
      77) say "CHAIN_HELD $1: the gate held every read for ${T1597_GATE_MAX:-14400} s, no job sent: $(grep -a '^GATE ' $D/chain/$pre$i$GEN.log | tail -n 1 | cut -c6-220)"; exit 10 ;;
      8|76) odd=$((odd + 1)); [ $odd -ge 3 ] && break; sleep 120 ;;
      9) echo "CPU_ONLY f201 at $(TZ=America/Toronto date '+%H:%M EST'): a job read under 32 chips: $(grep -ah CHIPS $D/chain/$pre$i$GEN.log | tail -n 1 | cut -c1-200)" > $ROWS; break ;;
      *) break ;;
    esac
  done
  say "CHAIN_FAIL $1: job $i of at most $most ended rc=$rc"; return 1
}

# 2. the leaves a Flash clip loads, written on the box over as many jobs as it takes; 3. the proof clip
run b 20 $BL $BENV || exit 4
run p 4 $PL $PENV || exit 5
run q 4 $PL2 $PENV || exit 5

# 4. the records beside the twin
for L in $PL $PL2 $BL; do mkdir -p $D/out/$L; scp -q -o BatchMode=yes -o ConnectTimeout=20 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || say "no record of $L"; done
scp -q -o BatchMode=yes -o ConnectTimeout=20 $BOX:$T/out/$PL/$PL-$CLIP.mp4 $BOX:$T/out/$PL/$PL-$CLIP.rows.npy $D/out/$PL/ || say "no mp4 or rows of $PL"
python3 - $TWIN $D/out/$PL/$PL-$CLIP.json $D/out/$PL2/$PL2-$CLIP.json $D/out/$BL/$BL-$CLIP.json > $ROWS <<'EOF'
import json, os, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
recs = [(p, json.load(open(p))) for p in sys.argv[1:] if os.path.exists(p)]
twin = recs[0][1]
for p, r in recs:
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "forwards": r.get("forwards"), "frames_shape": r.get("frames_shape"),
                      "step_t": r.get("step_t"), "marks": r.get("marks"), "host": r.get("host"),
                      "first_of_kind_in_process": r.get("first_of_kind_in_process"),
                      **{k: (r.get(k) if isinstance(r.get(k), dict) else str(r.get(k))[:16]) for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
by = dict(recs)
ok = all(p in by and all(by[p].get(k) == twin.get(k) for k in keys) for p in sys.argv[2:4])
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "both proof clips (two jobs) against", sys.argv[1])
EOF
# the box's 1-minute load at the start and end of each job of the proof label and its build label
grep -ahE 'job1597 .*(start|end) ' $D/chain/p*$GEN.log $D/chain/q*$GEN.log $D/chain/b*$GEN.log 2> /dev/null | cut -c1-220 | sed 's/^/LOAD /' >> $ROWS
# not byte-equal: PSNR over the lossless frames of the two clips (yuv420, uint8; CPU, one process, through fasth3-cpu)
TY=$(dirname $TWIN)/frames/$(basename ${TWIN%.json}).yuv; PY=$D/out/$PL/$PL-$CLIP.yuv
if grep -aq '^BYTES_DIFFER' $ROWS && [ -s $TY ]; then
  nice -n 19 rsync -a -z --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $BOX:$T/out/$PL/frames/$PL-$CLIP.yuv $PY || say "no yuv of $PL"
  [ -s $PY ] && { $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I -c '
import sys, numpy as np
a = np.fromfile(sys.argv[1], dtype=np.uint8); b = np.fromfile(sys.argv[2], dtype=np.uint8)
if a.size != b.size: print("PSNR_FRAMES sizes differ", a.size, b.size); raise SystemExit(0)
n = 243; a = a.reshape(n, -1, 1344); b = b.reshape(n, -1, 1344); h = a.shape[1] * 2 // 3
ps = lambda m: 99.0 if m == 0 else float(10 * np.log10(255.0 ** 2 / m))
per = [float(((a[i, :h].astype(np.float32) - b[i, :h].astype(np.float32)) ** 2).mean()) for i in range(n)]
allm = float(np.mean([float(((a[i].astype(np.float32) - b[i].astype(np.float32)) ** 2).mean()) for i in range(n)]))
w = int(np.argmax(per))
print("PSNR_FRAMES luma %.2f dB, all planes %.2f dB over %s (twin against proof clip); lowest frame %.2f dB at frame %d; first frame %.2f dB; frames equal %d of %d"
      % (ps(float(np.mean(per))), ps(allm), a.shape, ps(per[w]), w, ps(per[0]), sum(m == 0 for m in per), n))
' $TY $PY >> $ROWS 2>> $D/chain/psnr.err || say "psnr step failed (chain/psnr.err)"; }
fi
grep -a -E '^(BYTES_EQUAL|BYTES_DIFFER|PSNR_FRAMES)' $ROWS
say "CHAIN_DONE"
