#!/bin/bash
# relay1792.sh [deadline epoch] | pull REF | push REF | cmpref A B     (order o900, 20:07 PST 12-13)
# Local and model-free. Waits for each reference the second queue renders on yyz2-d35u02 (REFS, in order), then copies
# it through this host into yyz2-c21u08's task folder, DONE last: there the device dumps are, watch1792.sh makes the
# rows of ref-fl-s42-f4, and a bf16 reference is compared with its fp32 twin (cmpref1792.py; rows/<case>bf16.made).
# The first reference stopped by a pause (queue rc 75) or any other queue failure writes rows/queue2.failed (the wake
# probe reads it); a paused bf16 control is waited for.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-authors-ref; TTP=$R/tt-project/harness/bin/ttp
B=yyz2-d35u02; A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792; REFS=${REFS:-ref-fl-s42-f4 ref-text-s42-f4-bf16}
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"; RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "relay1792 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
mkdir -p $D/relay $D/rows
case ${1:-} in
pull) exec $TTP copy -- rsync -a --exclude pid --exclude node -e "$RS" $B:$T/$2/ $D/relay/$2/ ;;
push)
  r=$2; (cd $D/relay/$r && ls forward??.pt > /dev/null && sha256sum forward??.pt > RELAY.sha256) || exit 6
  $TTP copy -- rsync -a --exclude DONE -e "$RS" $D/relay/$r/ $A:$T/$r/ || exit 6
  timeout 300 $SSH $A "cd $T/$r && nice -n 19 sha256sum -c --quiet RELAY.sha256 && echo 'rendered on $B by the second queue (order o900), copied here' > RELAYED.txt" || exit 6
  exec $TTP copy -- rsync -a -e "$RS" $D/relay/$r/DONE $A:$T/$r/ ;;
cmpref) exec timeout 900 $SSH $A "cd $T && nice -n 19 venv/bin/python -I bin/cmpref1792.py $2 $3" ;;
esac
DEADLINE=${1:-$(($(date +%s) + 43200))}; first=1
for r in $REFS; do
  if [ ! -e $D/relay/$r.relayed ]; then
    last=
    while :; do
      [ "$(date +%s)" -lt "$DEADLINE" ] || { say "deadline reached at $r"; exit 4; }
      st=$(timeout 25 $SSH $B "cd $T 2> /dev/null && echo \"fw \$(ls $r/forward??.pt 2> /dev/null | wc -l) done \$(ls $r/DONE 2> /dev/null | wc -l) rc \$(cat detach/queue.rc 2> /dev/null || echo -)\"" 2> /dev/null) || st=
      [ -z "$st" ] || [ "$st" = "$last" ] || { say "$r on $B: $st"; last=$st; }
      case "$st" in
        *"done 1 "*) break ;;
        "" | *"rc -") ;;
        *"rc 75") [ $first = 0 ] || { echo "second queue paused (rc 75) before $r was done" > $D/rows/queue2.failed; say "paused before $r was done"; exit 5; } ;;
        *) echo "second queue ended (rc ${st##*rc }) before $r was done" > $D/rows/queue2.failed; say "queue ended before $r was done: $st"; exit 5 ;;
      esac
      sleep 300
    done
    $TTP lock --cpu --timeout 900 $B -- bash $0 pull $r || { echo "pull of $r from $B failed" > $D/rows/queue2.failed; say "pull of $r failed"; exit 6; }
    $TTP lock --cpu --timeout 1800 $A -- bash $0 push $r || { echo "push of $r to $A failed" > $D/rows/queue2.failed; say "push of $r failed"; exit 6; }
    touch $D/relay/$r.relayed; say "$r is on $A ($(du -sm $D/relay/$r | cut -f1) MB)"
  fi
  case $r in *-bf16)
    f=${r%-bf16}; k=$(echo $f | sed 's/^ref-//; s/-s42//; s/-f4/4/')
    $TTP lock --cpu --timeout 1800 $A -- bash $0 cmpref $r $f > $D/rows/${k}bf16.cmpref.txt 2>&1; echo "cmpref rc $?" > $D/rows/${k}bf16.made
    say "bf16 control $r against $f: $(cat $D/rows/${k}bf16.made)" ;;
  esac
  first=0
done
say "all relayed"; exit 0
