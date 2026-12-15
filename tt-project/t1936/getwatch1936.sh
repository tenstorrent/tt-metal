#!/bin/bash
# t1936, on the project host, detached: every 5 minutes ask yyz2-c21u08 to start the public download of the ErosMax
# low-step file (get1936.sh on the box: it looks at the room on /mnt/raid itself and fetches nothing without the
# file's rest + 100 G). Ends 0 when the file is there with our sha256, 6 on a mismatch (the box removed the file),
# 75 after CAP seconds. Lines: GETWATCH <the box's last line>; probe1936.sh reads the rc file.
BOX=yyz2-c21u08; D=/mnt/raid/smarton/fasth3-t1936; CAP=${CAP:-21600}; T0=$(date +%s); last=
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
while :; do
  [ $(( $(date +%s) - T0 )) -ge "$CAP" ] && { say "GETWATCH_CAP after $CAP s: $last"; exit 75; }
  o=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "cd $D || exit 3
    if [ -e v1t.safetensors ]; then echo GET_DONE \$(tail -n 1 get.log)
    elif tail -n 1 get.log 2> /dev/null | grep -q GET_MISMATCH; then tail -n 1 get.log
    elif flock -n get.lock true; then setsid nohup bash get1936.sh > /dev/null 2>&1 < /dev/null & sleep 3; tail -n 1 get.log
    else echo GET_RUNNING part \$(stat -c %s v1t.safetensors.part 2> /dev/null) B, free \$(df --output=avail -BG /mnt/raid | tail -n 1)
    fi" 2> /dev/null | tail -n 1 | cut -c1-200)
  [ "${o%% part*}" = "${last%% part*}" ] && [ "${o#*GET_WAIT}" = "$o" ] || say "GETWATCH $o"
  case $o in
    *GET_DONE*) say "GETWATCH_END file there, sha256 equal"; exit 0 ;;
    *GET_MISMATCH*) say "GETWATCH_END sha256 differs, the box removed the file"; exit 6 ;;
    *GET_RUNNING*|*GET_START*) last=$o; sleep 60 ;;
    *) last=$o; sleep 300 ;;
  esac
done
