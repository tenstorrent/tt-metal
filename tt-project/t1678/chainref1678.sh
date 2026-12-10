#!/bin/bash
# chainref1678.sh: stage task 1678's CPU reference job on yyz2-c31u02 and start it detached there; it does not wait
# for the render (probe-ref1678.sh reads its state). Run on the project host under `ttp detach --idle-ok`.
# Quad's window on that box (19:25 to 22:10 EST 12-09; t1659/c31/gobf16c31.sh:18-19): nothing of ours starts or copies
# there inside it, so this waits here until 22:10 EST first (WINDOW_WAIT=0 skips the wait; the job's own time gate
# stays). Every ssh or rsync runs under `ttp lock --shared yyz2-c31u02`. Writes only /mnt/raid/smarton/fasth3-t1678 there.
# Ends: "CHAINREF1678 started pid=<n>" exit 0; "CHAINREF1678 FAILED: ..." exit 1.
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; H=$R/tt-project/t1678
A=yyz2-c31u02; BOX=bh-glx-803-c31u02; T=/mnt/raid/smarton/fasth3-t1678
V=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/forward00.pt  # task 1542's fp32 forward 1, for the VCHECK line
SSHO="-o BatchMode=yes -o ConnectTimeout=20"
WIN_A=$(TZ=America/Toronto date -d '2026-12-09 19:25:00' +%s); WIN_B=$(TZ=America/Toronto date -d '2026-12-09 22:10:00' +%s)
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-240}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
HEAD_S=${HEAD_S:-0}  # our forward has the first turn on this host (coordinator's update of 21:45 EST 12-09)
say() { echo "[chainref1678 $(TZ=America/Toronto date '+%F %T %Z')] $*"; }
fail() { echo "CHAINREF1678 FAILED: $*"; exit 1; }
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }
lks() { timeout 150 $TTP lock --shared $A -- timeout 100 "$@"; }
FILES="$H/ref1678.py $H/jobref1678.sh $H/statusref1678.sh $H/cmpblk1678.py $R/tt-project/t1542/anchor1542.py"
for f in $FILES; do [ -s $f ] || fail "$f is missing"; done
grep -qx "$A" <($TTP config FastH3 machines.allowed 2> /dev/null | tr -d ' ",[]') || fail "$A is not on the machine list"
held=0
while [ "${WINDOW_WAIT:-1}" = 1 ]; do
  n=$(date +%s); { [ $n -ge $WIN_A ] && [ $n -lt $WIN_B ]; } || break
  [ $held = 1 ] || say "Quad's window on $A (19:25 to 22:10 EST): nothing staged or started before it is over"
  held=1; sleep 60
done
ok=0
for try in 1 2 3 4 5 6 7 8; do
  $TTP occupancy $A --step test > /dev/null 2>&1; [ $? = 75 ] && { say "a live stream holds $A: waiting"; sleep 120; continue; }
  lks ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && mkdir -p $T/bin $T/in" < /dev/null \
    && lk rsync -a -e "ssh $SSHO" --rsync-path="nice -n 19 rsync" $FILES $A:$T/bin/ && { ok=1; break; }
  say "stage try $try: not through"; sleep 60
done
[ $ok = 1 ] || fail "the files could not be staged on $A"
if [ -s $V ]; then
  ok=0
  for try in 1 2 3 4; do
    lk rsync -a --partial -e "ssh $SSHO" --rsync-path="nice -n 19 rsync" $V $A:$T/in/forward00-fp32.pt && { ok=1; break; }
    say "fp32 forward 1 try $try: not through"; sleep 60
  done
  [ $ok = 1 ] && say "task 1542's fp32 forward00.pt staged (VCHECK is made on the box)" \
    || say "task 1542's fp32 forward00.pt could not be staged: no VCHECK on the box, check v00.npy here"
else
  say "$V is not here: no VCHECK on the box"
fi
# the job starts by a relative path, so its command line names no FastH3 folder while it waits; one job per job.lock
out=""
for try in 1 2 3 4 5 6; do
  out=$(lks ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] || exit 9; cd $T/bin || exit 8
    if flock -n ../job.lock true; then
      CPUS=$CPUS THREADS=$THREADS NEED_GB=$NEED_GB LOAD_MAX=$LOAD_MAX GATE_S=$GATE_S HEAD_S=$HEAD_S setsid nohup bash jobref1678.sh > /dev/null 2>&1 < /dev/null &
      sleep 3
      if flock -n ../job.lock true; then echo \"ended=\$(cat ../state 2> /dev/null)\"; else echo \"new=\$(cat ../job.pid 2> /dev/null)\"; fi
    else echo \"held=\$(cat ../job.pid 2> /dev/null)\"; fi" < /dev/null 2> /dev/null)
  case $out in new=[0-9]*|held=[0-9]*|ended=done*) break ;; esac
  say "start try $try: not started ($out)"; out=""; sleep 60
done
case $out in
  new=[0-9]*) echo "CHAINREF1678 started pid=${out#new=}"; exit 0 ;;
  held=[0-9]*) echo "CHAINREF1678 started pid=${out#held=} (job.lock was held: that job runs already, no second start)"; exit 0 ;;
  ended=done*) echo "CHAINREF1678 started pid=0 (ref/DONE is there already: the job left at once)"; exit 0 ;;
esac
fail "the job could not be started on $A"
