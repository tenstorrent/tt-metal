#!/bin/bash
# chain1919.sh: the detached chain of task 1919 (blx04), from tt-project/t1918/chain1918.sh. It may be launched again
# at any time: a job that is sent is adopted (broker/<tag>.job), a job that ended for good is not sent twice.
#   ttp detach t1919-chain --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1919/chain1919.sh
# (a) reads task 1918's arms.env (FWDS, EXTRA: the same keys) -> the job tag and the job's command;
# (b) waits while a job of task 1916, 1891 or 1917 waits in the broker's queue (theirs go first), at the latest
#     until T1919_SEND_BY (15:18 PST 12-14, 40 minutes after this task's start); it never stops or moves a job;
# (c) runs templates/device-lint.sh on the command and sends ONE broker job through the kit's send.sh
#     (`tt-device-mcp run-bg ... -t 600 --preemptable`, BROKER_BOX_QUIET=1 as task 1918 had it, budget 570 s), from
#     task 1918's folder on the box (BROKER_BOX_Q), booked on task 1919;
# (d) waits for the job's end by send.sh's probe, then send.sh collect (which books the box-hours row);
# (e) a job that stopped on time (rc 7) is sent again with the same tag and goes on with the clips not yet written;
# (f) brings the clip folder back to /home/smarton/fasth3/data/t1918/out/<tag>/ (mp4 clips, rows, logs);
# (g) runs tt-project/t1918/dense1918.py as it is on the new clips and on task 1918's served-job clip, through
#     fasth3-cpu -> /home/smarton/fasth3/data/t1918/t1919/dense.json and dense-*.png;
# (h) last line of its log: CHAIN DONE rc=<n>  (0: clips read; 75: nothing sent or not ended; else the job's or
#     the reader's code).
# No device run, lock or reset here; nothing is stopped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
cd "$ROOT" || exit 2
H=$ROOT/tt-project/harness
K=$ROOT/tt-project/t1919
K8=$ROOT/tt-project/t1918
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1918
L=/home/smarton/fasth3/data/t1918
D=$L/t1919
SEND=$H/templates/broker-box/send.sh
O=$K/broker
WHAT="flash voice-split job"
SEND_BY=${T1919_SEND_BY:-1797290280} # 15:18:00 PST 12-14
JOB_MAX=${T1919_JOB_MAX:-14400}      # s from a send to the job's end (its place in the queue + 10 minutes)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
TTP=$H/bin/ttp
[ -x "$TTP" ] || TTP=ttp
export BROKER_BOX_QUIET=1 BROKER_BOX_Q=$Q
say() { echo "chain1919 $(date -u +%H:%M:%S): $*"; }
finish() {
  say "$2"
  echo "CHAIN DONE rc=$1"
  exit "$1"
}
mkdir -p "$O" "$L/out" "$D" || finish 2 "no state folder"
exec 8> "$O/chain.lock"
flock -n 8 || finish 75 "another chain1919.sh runs"

# (a) the arms
FWDS= EXTRA=
. "$K8/arms.env" || finish 2 "arms.env did not read"
fw=$(echo $FWDS | tr ' ' ',')
[[ $fw =~ ^[0-9]+(,[0-9]+)*$ ]] || finish 2 "arms.env: FWDS '$FWDS'"
for kv in $EXTRA; do
  [[ $kv =~ ^[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_.,:/+-]*$ ]] || finish 2 "arms.env: EXTRA token '$kv'"
done
TAG=vs-f${fw//,/-}
[ -z "$EXTRA" ] || TAG=$TAG-x$(printf '%s' "$EXTRA" | sha256sum | cut -c1-6)
CMD="bash $Q/bin/job1919.sh $TAG $fw $EXTRA"
say "arms: FWDS '$FWDS' EXTRA '$EXTRA' -> tag $TAG, command: $CMD"

queue_clear() { # (b) no job of tasks 1916, 1891, 1917 waits in the queue, or the send-by time is here
  local st rc n
  while :; do
    [ "$(date +%s)" -lt "$SEND_BY" ] || { say "the send-by time is here: sent now, behind what waits"; return 0; }
    st=$(timeout 40 "${SSH[@]}" "$BOX" 'tt-device-mcp status 2>&1 | sed -n "/^QUEUED/,/^RECENT/p"')
    rc=$?
    n=$(grep -cE '/t(1916|1891|1917)/' <<< "$st")
    if [ $rc = 0 ] && grep -q '^RECENT' <<< "$st" && [ "$n" = 0 ]; then
      say "no job of tasks 1916, 1891, 1917 waits in the broker's queue"
      return 0
    fi
    say "WAIT (read rc $rc): $n job(s) of tasks 1916, 1891, 1917 wait in the broker's queue"
    sleep 120
  done
}

sends=0 opened_nothing=0 code=
while :; do
  code=
  if [ -s "$O/$TAG.job" ]; then
    say "broker job $(cat "$O/$TAG.job") of tag $TAG is sent already: adopted"
  else
    [ ! -s "$O/$TAG.rec" ] || code=$(sed -n '1s/^RC \([0-9]*\) .*/\1/p' "$O/$TAG.rec")
    case "$code" in 0 | 6 | 137) say "tag $TAG ended before with rc $code: no new send"; break ;; esac
    [ $sends -lt 5 ] && [ $opened_nothing -lt 2 ] || { say "$sends sends, last rc ${code:-none}: no more sends"; break; }
    queue_clear
    # (c) the lint, then the one send (send.sh also asks `ttp occupancy` and the lint itself)
    "$H/templates/device-lint.sh" "$BOX" --timeout 600 1919 "$CMD"
    lrc=$?
    [ $lrc = 0 ] || finish $lrc "device-lint refused the send (rc $lrc): nothing sent"
    "$SEND" submit "$BOX" 1919 "$TAG" 570 -- $CMD
    src=$?
    sends=$((sends + 1))
    if [ $src != 0 ]; then
      [ $src = 75 ] || finish $src "send.sh submit rc $src: nothing sent"
      opened_nothing=$((opened_nothing + 1))
      say "send.sh submit rc 75 (occupancy or the broker took no job): once more in 5 minutes"
      sleep 300
      continue
    fi
  fi
  # (d) the job's end
  end=$(($(date +%s) + JOB_MAX))
  until "$SEND" probe "$BOX" 1919 "$TAG" > "$O/$TAG.probe" 2>&1; do
    [ "$(date +%s)" -lt "$end" ] || finish 75 "broker job $(cat "$O/$TAG.job" 2> /dev/null) has not ended in $JOB_MAX s: launch the chain again (it adopts the job)"
    sleep 30
  done
  "$SEND" collect "$BOX" 1919 "$TAG" "$WHAT"
  code=$?
  say "collect rc $code: $(head -n 1 "$O/$TAG.rec" 2> /dev/null)"
  case $code in
    0) break ;;
    7) say "the job stopped on time: the same tag is sent again and goes on" ;; # (e)
    1) sleep 30 ;;
    75) opened_nothing=$((opened_nothing + 1)); sleep 300 ;;
    *) break ;;
  esac
done

# (f) the clips and logs come back (also after a failed job: what it wrote is read)
frc=1
for try in 1 2 3; do
  "$TTP" copy -- rsync -a --partial --timeout=180 -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --exclude 'tmp-*' \
    "$BOX:$Q/out/$TAG/" "$L/out/$TAG/" && { frc=0; break; }
  say "fetch try $try failed"
  sleep 60
done
say "fetch rc $frc: $(ls "$L/out/$TAG" 2> /dev/null | grep -c '\.mp4$') clip(s) in $L/out/$TAG"

# (g) the dense reader, as it is, on the new clips beside task 1918's served-job clip
rrc=3
if ls "$L/out/$TAG"/*.mp4 > /dev/null 2>&1; then
  "$H/bin/fasth3-cpu" "$ROOT/python_env/bin/python" "$K8/dense1918.py" "$D" "$L/out/sc-f6-x483329/served-job-f6.mp4" "$L/out/$TAG"/*.mp4
  rrc=$?
  say "reader rc $rrc: $D/dense.json"
else
  say "no clip came back: the reader did not run"
fi
say "box-hours: $(cat "$O"/*.rec 2> /dev/null | grep -c '^RC ') collected job record(s) in $O (rows booked by send.sh collect as '$WHAT, <tag> ...')"
rc=${code:-75}
[ "$rc" != 0 ] || rc=$rrc
[ "$rc" != 0 ] || [ $frc = 0 ] || rc=5
finish "$rc" "ends: job rc ${code:-none}, fetch rc $frc, reader rc $rrc"
