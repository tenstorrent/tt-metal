#!/bin/bash
# t1891: the fix's device rows after job f1, one broker job at a time through chainh.sh (the kit's send.sh run).
# Stops at the first job whose rc on the box is not 0 (a hang or an error: nothing more is sent).
# usage: chainfix.sh <f1's detach rc file>
set -u
D=$(cd "$(dirname "$0")" && pwd)
L=/mnt/raid/smarton/fasth3-d30u08
T=$L/t1891/tree-07f7fdc43340
SEQ="T1891_LOAD=dit,traces T1891_TIMEOUT=60 T1891_SEEDS=41,42,42,42,43 T1891_VOICES=female6,male0,male0,female0,male1 T1891_UNTIMED=1 T1891_FIRST_CLIP_S=80"
KEYS="TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,T1891_KEEP=1,T1891_NEWVOICE=1,T1891_TAIL=40,T1891_TAIL_WHOLE=0,TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh"
rc() { timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $L/t1891/rc/$1" 2>/dev/null; }
clean() { local r; r=$(rc "$1"); echo "CHAINFIX $1 rc: ${r:-unread} at $(TZ=America/Los_Angeles date +%H:%M) PST"; [ "$r" = 0 ]; }
job() { # <tag> <arms> <quiet 0|1> <clips> <mesh> <title>
  if [ -n "$(rc "$1")" ]; then echo "CHAINFIX $1: already ran, not sent again"; else
    CHAINH_QUIET=$3 bash "$D/chainh.sh" "$1" $T 07f7fdc43340 "$2" 0 "$6" $SEQ T1891_CLIPS=$4 "T1891_KEYS=$KEYS,T1891_MESH=$5"
  fi
  clean "$1" || { echo "CHAINFIX stop: $1 is not clean, nothing more is sent"; exit 0; }
}
while [ ! -e "$1" ]; do sleep 20; done
clean f1 || { echo "CHAINFIX stop: f1 is not clean, nothing more is sent"; exit 0; }
job f3 off,on1 1 5 line "t1891 f3: the halo row fix, split off then on, serving's line fabric set, 5 clips each: byte equality and voice encode seconds"
job f2 on1 0 20 line "t1891 f2: the halo row fix, split on, serving's line fabric set, the 18-clip sequence that hung"
job f4 on1 0 20 line8k "t1891 f4: the halo row fix, split on, line fabric with the 8192 B payload, the 18-clip sequence"
job f5 on1 0 20 line "t1891 f5: f2 again as a separate job"
echo "CHAINFIX done"
