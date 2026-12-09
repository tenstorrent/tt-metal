#!/bin/bash
# t1594 chain, blx04 side. Waits for the set-up markers on yyz2-d26u08, counts the chips under the lock (read only;
# under 32 it stops: no device job), then sends the leaf-build jobs and the proof job, each as its own direct run under
# `ttp lock yyz2-d26u08` (it waits in the lock's queue, so Quad's run yields at its step boundary; the lock is free for
# Quad between jobs), then sets the proof clip's record beside its blx04 twin in $D/ROWS.txt, with the box's 1-minute
# load at the job's start and end. It judges nothing and writes no READY file.
# Usage: ttp detach chain1594 --idle-ok "waits on yyz2-d26u08 jobs" -- tt-project/t1594/chain1594.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
D=/home/smarton/fasth3/data/t1594
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
BL=flashon-d26b; PL=flashon-d26   # the label whose jobs build the leaves, and the proof label (no build switch)
TWIN=${T1594_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$CLIP.json}
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box (it ends by
  # itself inside its budget), so the other side never starts on chips our job still holds
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1594.sh flash "$1" "$2" "$3" "$PLAN" "${@:4}"; rc=$?   # tag, budget, label, plan, [env file]
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out

# 1. the set-up markers (the weights fetch and the build on the box run beside this chain); at most 150 min
for i in $(seq 150); do
  M=$($SSH $BOX "cd $T && ls DONE-small DONE-src DONE-build DONE-venv DONE-check DONE-flash DONE-base 2> /dev/null | wc -l") || M=no-ssh
  [ "$M" = 7 ] && break
  [ $i = 150 ] && { say "CHAIN_FAIL set-up markers: $M of 7 after 150 min"; exit 3; }
  sleep 60
done
say "set-up markers: 7 of 7"

# 1b. the first device step: a read-only chip read under the lock (it opens no chip): PCI functions, device nodes and
# the chips whose firmware answers the driver. Under 32: no device is opened. Quad repairs the box, never we: the
# chain reads again every 2 minutes, reminds Quad once after T1594_REMIND_AT (epoch) and gives up after 5 hours.
REMIND_AT=${T1594_REMIND_AT:-0}; W0=$(date +%s); last=
while :; do
  $P/harness/bin/ttp lock --timeout 1500 $BOX -- $SSH $BOX $T/bin/job1594.sh chips > $D/chain/chips.log 2>&1; rc=$?
  line=$(grep -a CHIPS $D/chain/chips.log | tail -n 1 | cut -c1-220); key="$rc ${line%%, load*}"
  [ "$key" = "$last" ] || say "chips rc=$rc: $line"
  last=$key; now=$(date +%s)
  [ $rc = 0 ] && break
  if [ $rc = 9 ]; then
    echo "CPU_ONLY yyz2-d26u08 at $(TZ=America/Toronto date '+%H:%M EST'): no device job, chip read rc=9: $line" > $D/ROWS.txt
    if [ $REMIND_AT -gt 0 ] && [ $now -ge $REMIND_AT ] && [ ! -e $D/chain/reminded ] && [ -s $D/REMIND.txt ]; then
      : > $D/chain/reminded
      $P/harness/bin/ttp note --to Quad "$(cat $D/REMIND.txt) Our read at $(TZ=America/Toronto date '+%H:%M EST'): ${line#* EST } [Authored by AI]" > $D/chain/remind.log 2>&1
      say "reminder to Quad: rc=$?"
    fi
  fi
  [ $((now - W0)) -ge 18000 ] && { say "CHAIN_STOP chips: no device job after 5 h (last rc=$rc)"; exit 6; }
  sleep 120
done
rm -f $D/ROWS.txt

job() {  # job <tag> <label> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock --timeout 1500 $BOX -- $P/t1594/chain1594.sh _job $tag 570 "$@" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 1 min"; sleep 60
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "d26-$tag" "yyz2-d26u08 job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

run() {  # run <tag prefix> <most jobs> <label> [env file]: sends the job again while it stops on time
  local pre=$1 most=$2 i=0 rc; shift 2
  $SSH $BOX "test -e $T/out/$1/done" && { say "$1: done already"; return 0; }
  while :; do
    i=$((i + 1)); job $pre$i-$(date +%H%M%S) "$@"; rc=$?
    [ $rc = 0 ] && return 0
    { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt $most ] && continue
    [ $rc = 9 ] && echo "CPU_ONLY yyz2-d26u08: a job read under 32 chips: $(grep -a CHIPS $D/chain/*.log | tail -n 1 | cut -c1-200)" > $D/ROWS.txt
    say "CHAIN_FAIL $1: job $i of at most $most ended rc=$rc"; return 1
  done
}

# 2. the leaves a Flash clip loads, written on the box over as many jobs as it takes; 3. the proof clip
run b 14 $BL build.env || exit 4
run p 3 $PL || exit 5

# 4. the records beside the twin
for L in $PL $BL; do mkdir -p $D/out/$L; scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || say "no record of $L"; done
scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$PL/$PL-$CLIP.mp4 $BOX:$T/out/$PL/$PL-$CLIP.rows.npy $D/out/$PL/ || say "no mp4 or rows of $PL"
python3 - $TWIN $D/out/$PL/$PL-$CLIP.json $D/out/$BL/$BL-$CLIP.json > $D/ROWS.txt <<'EOF'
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
ok = len(recs) > 1 and all(recs[1][1].get(k) == twin.get(k) for k in keys)
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "proof clip against", sys.argv[1])
EOF
# the box's 1-minute load at the start and end of each job of the proof label and its build label
grep -ahE 'job1594 .*(start|end) ' $D/chain/p*.log $D/chain/b*.log 2> /dev/null | cut -c1-200 | sed 's/^/LOAD /' >> $D/ROWS.txt
# not byte-equal: PSNR over the lossless frames of the two clips (yuv420, uint8; CPU, one process, through fasth3-cpu)
TY=$(dirname $TWIN)/frames/$(basename ${TWIN%.json}).yuv; PY=$D/out/$PL/$PL-$CLIP.yuv
if grep -aq '^BYTES_DIFFER' $D/ROWS.txt && [ -s $TY ]; then
  nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $BOX:$T/out/$PL/frames/$PL-$CLIP.yuv $PY || say "no yuv of $PL"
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
' $TY $PY >> $D/ROWS.txt 2>> $D/chain/psnr.err || say "psnr step failed (chain/psnr.err)"; }
fi
grep -a -E '^(BYTES_EQUAL|BYTES_DIFFER|PSNR_FRAMES)' $D/ROWS.txt
say "CHAIN_DONE"
