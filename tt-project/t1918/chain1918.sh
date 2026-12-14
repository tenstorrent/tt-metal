#!/bin/bash
# chain1918.sh: the detached chain of task 1918 (blx04; the wait of tt-project/t1913/wait-send.sh, the sender
# of tt-project/harness/templates/broker-box/send.sh). It may be launched again at any time: a job that is sent is
# adopted (broker/<tag>.job), a job that ended for good is not sent twice (broker/<tag>.rec).
#   ttp detach t1918-chain --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1918/chain1918.sh
# (a) reads arms.env (FWDS, EXTRA) -> the job tag and the job's command;
# (b) waits until two reads of the broker's job list 40 s apart both show no job of task 1916 running or waiting
#     (its jobs go first); it never stops or moves a job;
# (c) runs templates/device-lint.sh on the command and sends ONE broker job through the kit's send.sh
#     (`tt-device-mcp run-bg ... -t 600 --preemptable`, BROKER_BOX_QUIET=1, budget 570 s);
# (d) waits for the job's end by send.sh's probe (the job's rc file or its live broker row), then send.sh collect
#     (which books the box-hours row with the job's real seconds);
# (e) a job that stopped on time (rc 7) is sent again with the same tag and goes on with the clips not yet written;
# (f) brings the clip folder back to /home/smarton/fasth3/data/t1918/out/<tag>/ (mp4 clips, rows, logs);
# (g) runs the reader (read1918.py) through fasth3-cpu -> /home/smarton/fasth3/data/t1918/rows.md, rows.json, grids;
# (h) box-hours: the row is the one send.sh collect wrote ("flash start+voice scene-cut job, <tag> (broker job ..)");
# (i) last line of its log: CHAIN DONE rc=<n>  (0: all clips read; 75: nothing sent or not ended; else the job's
#     or the reader's code).
# No device run, lock or reset here; nothing is stopped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
cd "$ROOT" || exit 2
H=$ROOT/tt-project/harness
K=$ROOT/tt-project/t1918
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1918
L=/home/smarton/fasth3/data/t1918
SEND=$H/templates/broker-box/send.sh
O=$K/broker
WHAT="flash start+voice scene-cut job"
WAIT_MAX=${T1918_WAIT_MAX:-21600} # s to wait for task 1916's jobs
JOB_MAX=${T1918_JOB_MAX:-14400}   # s from a send to the job's end (its place in the queue + 10 minutes)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
TTP=$H/bin/ttp
[ -x "$TTP" ] || TTP=ttp
export BROKER_BOX_QUIET=1
say() { echo "chain1918 $(date -u +%H:%M:%S): $*"; }
finish() {
  say "$2"
  echo "CHAIN DONE rc=$1"
  exit "$1"
}
mkdir -p "$O" "$L/out" || finish 2 "no state folder"
exec 8> "$O/chain.lock"
flock -n 8 || finish 75 "another chain1918.sh runs"

# (a) the arms
FWDS= EXTRA=
. "$K/arms.env" || finish 2 "arms.env did not read"
fw=$(echo $FWDS | tr ' ' ',')
[[ $fw =~ ^[0-9]+(,[0-9]+)*$ ]] || finish 2 "arms.env: FWDS '$FWDS'"
for kv in $EXTRA; do
  [[ $kv =~ ^[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_.,:/+-]*$ ]] || finish 2 "arms.env: EXTRA token '$kv'"
done
TAG=sc-f${fw//,/-}
[ -z "$EXTRA" ] || TAG=$TAG-x$(printf '%s' "$EXTRA" | sha256sum | cut -c1-6)
CMD="bash $Q/bin/job1918.sh $TAG $fw $EXTRA"
say "arms: FWDS '$FWDS' EXTRA '$EXTRA' -> tag $TAG, command: $CMD"

clear_1916() { # (b) two reads of the broker's job list 40 s apart, both without a job of task 1916
  local end=$(($(date +%s) + WAIT_MAX)) ok=0 st rc
  while :; do
    st=$(timeout 40 "${SSH[@]}" "$BOX" 'tt-device-mcp status 2>&1 | sed -n "1,/^RECENT/p"')
    rc=$?
    if [ $rc = 0 ] && grep -q '^RUNNING' <<< "$st" && grep -q '^RECENT' <<< "$st" && ! grep -qE '/t1916/|t1916|task 1916' <<< "$st"; then
      ok=$((ok + 1))
      [ $ok -lt 2 ] || { say "no job of task 1916 runs or waits (2 reads 40 s apart)"; return 0; }
      sleep 40
      continue
    fi
    ok=0
    say "WAIT (read rc $rc): $(grep -cE '/t1916/|t1916|task 1916' <<< "$st") job line(s) of task 1916 in the broker's list"
    [ "$(date +%s)" -lt "$end" ] || return 75
    sleep 60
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
    clear_1916 || finish 75 "task 1916's jobs did not clear in $WAIT_MAX s: nothing sent"
    # (c) the lint, then the one send (send.sh also asks `ttp occupancy` and the lint itself)
    "$H/templates/device-lint.sh" "$BOX" --timeout 600 1918 "$CMD"
    lrc=$?
    [ $lrc = 0 ] || finish $lrc "device-lint refused the send (rc $lrc): nothing sent"
    "$SEND" submit "$BOX" 1918 "$TAG" 570 -- $CMD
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
  until "$SEND" probe "$BOX" 1918 "$TAG" > "$O/$TAG.probe" 2>&1; do
    [ "$(date +%s)" -lt "$end" ] || finish 75 "broker job $(cat "$O/$TAG.job" 2> /dev/null) has not ended in $JOB_MAX s: launch the chain again (it adopts the job)"
    sleep 30
  done
  "$SEND" collect "$BOX" 1918 "$TAG" "$WHAT"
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

# (g) the reader
rrc=3
if ls "$L"/out/*/*.mp4 > /dev/null 2>&1; then
  "$H/bin/fasth3-cpu" "$ROOT/python_env/bin/python" "$K/read1918.py" "$L" "$L"/out/*/ \
    --ex1 "$L/in/ex1-first.png" --t1808 "$L/in/t1808-first.png"
  rrc=$?
  say "reader rc $rrc: $L/rows.md"
else
  say "no clip came back: the reader did not run"
fi
# (h) the box-hours row of each job is the one send.sh collect wrote
say "box-hours: $(cat "$O"/*.rec 2> /dev/null | grep -c '^RC ') collected job record(s) in $O (rows booked by send.sh collect as '$WHAT, <tag> ...')"
rc=${code:-75}
[ "$rc" != 0 ] || rc=$rrc
[ "$rc" != 0 ] || [ $frc = 0 ] || rc=5
finish "$rc" "ends: job rc ${code:-none}, fetch rc $frc, reader rc $rrc"
