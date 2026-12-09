#!/bin/bash
# gobf16c31.sh: the one chain of task 1659's bf16 forward 1 of arm lxr-fl (authors' code, CPU only) on yyz2-c31u02, run
# on the project host under `ttp detach`. The coordinator's word of 16:34 EST 12-09 moved the forward here from
# yyz2-c21u08 (Quad power-cycles that box and waits for our processes to be off it). It stages, starts jobbf16c31.sh
# there (which builds the environment, fetches the weights, waits for the load and runs the forward), watches it, starts
# it again from its saved state after a host reboot or an owner's pause, and fetches forward 1. It starts no device job
# and opens no chip. Every ssh or rsync batch runs under `ttp lock --shared yyz2-c31u02`, at most 280 s.
# Markers in $M make a restart of this chain repeat nothing. The note to Quad (marker told) and the ledger entry
# (marker ledger) are made by the task's run before the launch.
# Exits: 0 fetched (or an end marker is there), 3 a wait's deadline (marker DEADLINE), 4 failed (marker FAILED).
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1659
STAGE=$D/stage/fasth3-bf16c31; F=$D/bf16-lxr-fl-s44; M=$D/bf16c31-started; LOG=$D/gobf16c31.log
A=yyz2-c31u02; BOX=bh-glx-803-c31u02; T=/mnt/raid/smarton/fasth3-t1659/cpubf16
MEM_GB=${MEM_GB:-200}; CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
POLL_S=${POLL_S:-300}; MAX_LAUNCH=${MAX_LAUNCH:-8}; DEADLINE_S=${DEADLINE_S:-57600}; DOWN_S=${DOWN_S:-10800}
SSHO="-o BatchMode=yes -o ConnectTimeout=20"
mkdir -p $M
say() { echo "[gobf16c31 $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
end() { echo "$2" > $M/$1; say "$1: $2"; [ $1 = FAILED ] && exit 4; exit 3; }
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }
for e in fetched FAILED DEADLINE; do [ -e $M/$e ] && { say "end marker $e is there: $(cat $M/$e)"; [ $e = fetched ] && exit 0; [ $e = FAILED ] && exit 4; exit 3; }; done
[ -e $M/told ] && [ -e $M/ledger ] || end FAILED "the note to Quad (marker told) or the ledger entry (marker ledger) is missing: nothing starts"
grep -qx "$A" <($TTP config FastH3 machines.allowed 2>/dev/null | tr -d ' ",[]') || end FAILED "$A is not on the machine list"
t_start=$(date +%s)
if [ ! -e $M/staged ]; then
  (cd $STAGE && sha256sum -c --quiet MANIFEST.sha256) || end FAILED "the local stage does not match its manifest"
  ok=0
  for try in 1 2 3 4 5 6 7 8; do
    $TTP occupancy $A --step test > /dev/null 2>&1; [ $? = 75 ] && { say "a live stream holds $A: waiting"; sleep 120; continue; }
    lk rsync -a --partial -e "ssh $SSHO" --rsync-path="mkdir -p $T && nice -n 19 rsync" $STAGE/ $A:$T/ >> $LOG 2>&1 && { ok=1; break; }
    say "stage try $try: not through yet"; sleep 60
  done
  [ $ok = 1 ] || end DEADLINE "the stage could not be copied to $A in 8 tries"
  date -u +%FT%TZ > $M/staged; say "staged to $A:$T"
fi
launch() {
  n=$(cat $M/launches 2>/dev/null || echo 0)
  [ "$n" -ge "$MAX_LAUNCH" ] && end FAILED "$n launches and no forward: see $A:$T/detach/bf16.log"
  lk ssh $SSHO $A "mkdir -p $T/detach && cd $T/detach && rm -f bf16.rc && { setsid nohup bash -c 'env CPUS=$CPUS THREADS=$THREADS NEED_GB=$MEM_GB LOAD_MAX=$LOAD_MAX GATE_S=$GATE_S bash $T/bin/jobbf16c31.sh bf16ref1542.py >> bf16.log 2>&1; echo \$? > bf16.rc' > /dev/null 2>&1 < /dev/null & }" \
    || { say "launch: the host did not take the command"; return 1; }
  echo $((n + 1)) > $M/launches; date -u +%FT%TZ >> $M/launched; say "launch $((n + 1)) on $A"
}
t_ok=$(date +%s); t_beat=$(date +%s); first=1
while :; do
  now=$(date +%s)
  [ $((now - t_start)) -ge "$DEADLINE_S" ] && end DEADLINE "no forward 1 after $DEADLINE_S s of this chain: see $D/gobf16c31.last"
  st=$(lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && bash $T/bin/statusbf16c31.sh" 2> /dev/null)
  if ! echo "$st" | grep -q '^sig: '; then
    [ $((now - t_ok)) -ge "$DOWN_S" ] && end DEADLINE "$A gave no status for $DOWN_S s"
    say "no status from $A (a reboot, the route or the lock): next look in $POLL_S s"; sleep $POLL_S; continue
  fi
  t_ok=$now; echo "$st" > $D/gobf16c31.last
  sig=$(echo "$st" | sed -n 's/^sig: //p'); rc=$(echo "$st" | sed -n 's/^job: //p'); alive=$(echo "$st" | sed -n 's/^alive: //p')
  stop=$(echo "$st" | sed -n 's/^stop: //p')
  case $sig in *"done=1"*) break ;; esac
  if [ "$alive" != 1 ]; then
    case "$rc" in
      ""|75|76)
        if [ "$stop" = 1 ]; then say "an owner's stop file is on $A: waiting for it to go"
        elif [ "$rc" = 76 ] && [ $first = 0 ]; then say "the job did not start (rc 76: memory or another render): next try in 600 s"; sleep 600; launch
        else launch; fi ;;
      *) end FAILED "the job ended with rc $rc: $(echo "$st" | tail -n 3 | tr '\n' ' ' | cut -c1-300)" ;;
    esac
  fi
  first=0
  if [ $((now - t_beat)) -ge 6000 ]; then
    t_beat=$now
    $TTP obligation progress o569 "the bf16 forward 1 of arm lxr-fl runs on $A (CPU only): $sig; $(echo "$st" | sed -n 's/^blk: //p' | cut -c1-120)" --task 1659 > /dev/null 2>&1
  fi
  sleep $POLL_S
done
say "forward 1 is kept on $A: fetching"
ok=0
for try in 1 2 3 4 5 6 7 8; do
  lk rsync -a --partial -e "ssh $SSHO" --rsync-path="nice -n 19 rsync" --exclude 'noise-*.pt' --exclude text-state.pt --exclude block-ckpt.pt \
    $A:$T/bf16-lxr-fl-s44/ $F/ >> $LOG 2>&1 && [ -e $F/DONE ] && [ -e $F/forward00.pt ] && { ok=1; break; }
  say "fetch try $try: not through yet"; sleep 60
done
[ $ok = 1 ] || end DEADLINE "forward 1 is kept on $A:$T/bf16-lxr-fl-s44 but the fetch did not get through in 8 tries"
date -u +%FT%TZ > $M/fetched; say "fetched: $F ($(ls $F | wc -l) files)"
exit 0
