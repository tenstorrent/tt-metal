#!/bin/bash
# chain-r234.sh: task 1868, the re-times R2 (two jobs), R3 and R4 on yyz2-d30u08, one broker job after the other
# through the kit's send.sh with the quiet kit on. A tag already sent is adopted by send.sh, so this can be started
# again after a stop. R3 runs only once its files are staged (marker /home/smarton/fasth3/data/t1868/r3.staged).
H=/home/smarton/fasth3/tt-metal/tt-project/harness; S=$H/templates/broker-box/send.sh
export BROKER_BOX_QUIET=1 BROKER_BOX_STATE=/home/smarton/fasth3/data/t1868/broker
K=/mnt/raid/smarton/fasth3-d30u08/t1868
run() {
  local tag=$1 what=$2 rc; shift 2
  echo "== $tag sent $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  "$S" run yyz2-d30u08 1868 "$tag" 570 "$what" -- "$@"; rc=$?
  echo "== $tag ended rc $rc $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  ttp progress report result --key "$tag" "broker job of tag $tag ended, sender rc $rc" > /dev/null 2>&1
}
run r2a "R2 Flash voice against its plain twin, 6 forwards, timing" bash $K/r2.sh t1868r2a tree-bd5ff4ccf50e a c
run r2b "R2 Flash voice against its plain twin, 4 forwards, timing" bash $K/r2.sh t1868r2b tree-bd5ff4ccf50e a4 c4
if [ -e /home/smarton/fasth3/data/t1868/r3.staged ]; then
  run r3a "R3 ErosMax split recipe with a voice, tip against parent, timing" bash $K/r3.sh r3a r3.procs
else echo "== r3a not sent: not staged"; fi
run r4a "R4 LightX2V sheet + first + last scene A, 8 forwards against 4, timing" bash $K/box1868r4.sh A-fl
