#!/bin/bash
# chain1932.sh (task 1932, project host, detached): what follows the device job a2 without a model run.
# Waits for the kit's run of job a2 (its detach rc file), then by its code:
#   0  -> post1932.sh decode pull tracks measure (each try again after a lost route, up to 12 tries, 60 s apart)
#   7  -> the job sent again with the same tag (kept seeds are skipped), at most twice
#   else -> stops and says the code (a killed or hung job goes to Quad in a note: not from here)
# Progress lines go to chain.state beside this script; the last line starts with END.
# Use: chain1932.sh <rc file of the kit's detached run>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; K=$P/harness/templates/broker-box/send.sh
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1932
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
ST=$P/t1932/chain.state
say() { echo "[chain1932 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a $ST; }
cd $P/.. || exit 3; export PATH=$P/harness/bin:$PATH
rcf=$1; code=""
for i in $(seq 1 200); do [ -s "$rcf" ] && { code=$(tr -dc '0-9' < "$rcf"); break; }; sleep 20; done
[ -n "$code" ] || { say "END the kit's run has no code after 66 minutes"; exit 6; }
say "kit run 1: code $code"
n=1
while [ "$code" = 7 ] && [ $n -le 2 ]; do
  n=$((n + 1))
  for t in 1 2 3 4 5; do
    $K run $B 1932 a2 570 "Flash a2 seeds 42-44 on the tip, serving set (send $n: the seeds left)" -- bash $Q/bin/job1932.sh \
      $T/t1925/tree-c43101b15110 c43101b15110 $T/build-91b739f8f40b $T/build-a29b7b89691c > $P/t1932/send$n.log 2>&1; code=$?
    [ "$code" = 255 ] || [ "$code" = 75 ] || break
    sleep 60
  done
  say "kit run $n: code $code ($(grep -o 'RC [0-9]* SECONDS [0-9]*' $P/t1932/send$n.log | tail -n 1))"
done
[ "$code" = 0 ] || { say "END device job code $code: no post step"; exit 7; }
tr=""
for t in $(seq 1 12); do
  [ -n "$tr" ] || tr=$(timeout 40 $SSH $B "grep -o '\"target_audio_rows\": [0-9]*' $Q/out/a2/dump/s42/meta.json" 2> /dev/null | grep -o '[0-9]*$')
  if [ -n "$tr" ]; then
    TR=$tr bash $P/t1932/post1932.sh decode pull tracks measure >> $P/t1932/post.log 2>&1; rc=$?
    say "post try $t (target rows $tr): rc $rc: $(tail -n 1 $P/t1932/post.log | cut -c1-160)"
    [ $rc = 0 ] && { say "END ok"; exit 0; }
  else say "post try $t: no route to $B yet"
  fi
  sleep 60
done
say "END the post step did not pass in 12 tries"; exit 8
