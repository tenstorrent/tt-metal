#!/bin/bash
# task 1446: continue a render of ours that was paused (stop signal to its own pid) to make room for a Quad run.
#   ttp detach resume-<box> --step none --resumable --idle-ok "waits on Quad's box-status row" -- \
#     bash tt-project/t1446/bean/resume1446.sh ALIAS PID
# Every 120 s it reads Quad's and tt-buddy's status files through boxok1446.py (read only). After 2 free looks in a
# row it sends the continue signal to PID on ALIAS, only if that pid is still our ref1446.py render in state T, and
# ends. A pid that is gone or already running ends it too. It gives up after 8 h and leaves the render paused.
set -u
A=$1; P=$2
R=/home/smarton/fasth3/tt-metal/tt-project/t1446
D=/home/smarton/fasth3/data/t1446
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')] $*" | tee -a "$D/resume-$A.log"; }
free=0; end=$(( $(date +%s) + 28800 ))
while [ "$(date +%s)" -lt $end ]; do
  st=$(timeout 40 $SSH "$A" "ps -o stat=,args= -p $P 2>/dev/null | cut -c1-200") || { sleep 120; continue; }
  case "$st" in
    "") say "pid $P on $A is gone: nothing to continue"; exit 0 ;;
    *ref1446.py*) ;;
    *) say "pid $P on $A is not our render ($st): left alone"; exit 0 ;;
  esac
  case "$st" in T*) ;; *) say "pid $P on $A is not paused (${st%% *}): nothing to do"; exit 0 ;; esac
  look=$(python3 -I "$R/boxok1446.py" "$A"); rc=$?
  if [ $rc = 0 ]; then free=$((free + 1)); else free=0; fi
  echo "$(date -u +%FT%TZ) looks=$free ${look:0:260}" > "$D/resume-$A.state"
  if [ $free -ge 2 ]; then
    timeout 40 $SSH "$A" "kill -CONT $P" && { say "continued pid $P on $A after 2 free looks (${look:0:200})"; exit 0; }
    say "the continue signal did not reach $A: next look"; free=1
  fi
  sleep 120
done
say "8 h without 2 free looks: pid $P on $A stays paused"
exit 0
