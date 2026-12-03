#!/bin/bash
# t1188: the CPU reference's resume after a memory-floor stop, model-free (written in run 4394, after the floor
# stopped the first run at forward 23 of 49: tt-project/t1188/floor.stopped).
# Launch: ttp detach ref1188 --resumable --cores 4 --mem-gb 140 --idle-ok "<why>" -- bash resume1188.sh
# The job's name stays ref1188, so after1188.sh <this run's dir> reads its ref1188.rc and ref1188.log as before.
# Loop, at most MAX_TRIES starts and 10 h:
# 1. waits until MemAvailable is at least 240 GB on three reads 20 s apart (the spec's start condition; the
#    coordinator's update of 20:23 PST 12-02: start as soon as it is);
# 2. starts ref1188.sh (it replays every kept forward and goes on from the first missing one). ref1188.sh execs
#    fasth3-cpu, which execs python, so the child's pid is the python process;
# 3. keeps the floor the update asked for: every 20 s, under 60 GB it sends SIGTERM to that child (this script's own,
#    its command line checked first), writes a line to floor.stopped and a task note, and goes back to 1;
# 4. every 60 min writes the forward count as the task's progress (ttp progress, ttp obligation progress o426).
# Exit 0: the reference ended clean (its log line "REF1188 ok"). 4: the 10 h or the tries ran out. Else the
# reference's own exit code (a failure that is not a floor stop).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1188; T=$P/harness/bin/ttp
OUT=/home/smarton/fasth3/data/t1188/ref/ex4-s44-f22
START_GB=240; FLOOR_GB=60; MAX_TRIES=6
avail() { awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%F %H:%M:%S PST'; }
nfwd() { ls "$OUT" 2>/dev/null | grep -c '^fwd-[0-9]*\.npy$'; }
end=$(( $(date +%s) + 10 * 3600 )); tries=0; lastrep=0
report() {  # $1: what the reference is doing now
  local t n; t=$(date +%s); n=$(nfwd)
  [ $(( t - lastrep )) -ge 3600 ] || return 0
  lastrep=$t
  "$T" progress report result --key t1188-wait "CPU reference $1: $n of 49 forwards kept ($OUT), start $tries" \
    --eta $(( t + (49 - n) * 300 + 420 )) --eta-basis "$(( 49 - n )) forwards left at about 300 s each, plus 7 min for the decode" || true
  "$T" obligation progress o426 "task 1188: CPU reference of Sulphur 3 at 50 steps $1, $n of 49 forwards kept in $OUT; device twin done (blx04 job 345, $D/twin.log); rule file /home/smarton/fasth3/private/sulphur3/cpu-full/RULE.txt" || true
}
while :; do
  ok=0
  while [ "$ok" -lt 3 ]; do
    [ "$(date +%s)" -lt "$end" ] || { echo "resume1188 $(now): 10 h ran out waiting for $START_GB GB (now $(avail) GB)"; exit 4; }
    if [ "$(avail)" -ge "$START_GB" ]; then ok=$(( ok + 1 )); else ok=0; fi
    report "waits for $START_GB GB of host memory (now $(avail) GB)"
    [ "$ok" -ge 3 ] || sleep 20
  done
  [ "$tries" -lt "$MAX_TRIES" ] || { echo "resume1188 $(now): $MAX_TRIES starts used"; exit 4; }
  tries=$(( tries + 1 ))
  echo "resume1188 $(now): start $tries with $(avail) GB available, $(nfwd) of 49 forwards kept"
  bash "$D/ref1188.sh" &
  PID=$!
  stopped=0
  while kill -0 "$PID" 2>/dev/null; do
    sleep 20
    a=$(avail)
    if [ "$a" -lt "$FLOOR_GB" ] && [ "$stopped" = 0 ] && kill -0 "$PID" 2>/dev/null; then
      if tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | grep -q 't1188/ref1188\.py'; then
        msg="$(date '+%F %H:%M:%S %Z') MemAvailable $a GB, under the $FLOOR_GB GB floor: SIGTERM to the t1188 CPU reference (pid $PID, start $tries); resumable, $(nfwd) forwards kept; resume1188.sh starts it again at $START_GB GB"
        echo "$msg" | tee -a "$D/floor.stopped"
        kill -TERM "$PID"
        stopped=1
        "$T" note "t1188: $msg" || true
      fi
    fi
    report "runs (start $tries)"
  done
  wait "$PID"; rc=$?
  echo "resume1188 $(now): start $tries ended rc $rc, $(nfwd) of 49 forwards kept, floor stop $stopped"
  if [ "$rc" = 0 ] && [ -e "$OUT/latent-video.npy" ]; then exit 0; fi
  if [ "$stopped" = 1 ] || [ "$rc" = 75 ]; then sleep 60; continue; fi
  exit "$rc"
done
