#!/bin/bash
# t1891: the direct voice rows of the fix, split off then on in one broker job (encodes only, serving's line fabric
# set), sent after the main chain. It ends with the line the Flash chain waits for (`CHAINFIX done`), or with
# `CHAINFIX stop` when the main chain or this job is not clean. usage: chainrows.sh <the log of the main chain>
set -u
D=$(cd "$(dirname "$0")" && pwd)
MAIN=${1:?the log of the main chain}
L=/mnt/raid/smarton/fasth3-d30u08
KEYS="TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh,TT_METAL_KERNEL_PATH=$L/t1891/tree-c1386094baad,T1891_MESH=line"
box() { timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "$1" 2> /dev/null; }
rc() { box "cat $L/t1891/rc/$1"; }
for i in $(seq 1 480); do
  grep -q "^CHAINFIX done" "$MAIN" && break
  grep -q "^CHAINFIX stop" "$MAIN" && { echo "CHAINFIX stop: the main chain stopped, nothing is sent"; exit 0; }
  [ -e "${MAIN%.log}.rc" ] && ! grep -q "^CHAINFIX done" "$MAIN" && {
    echo "CHAINFIX stop: the main chain ended without its done line, nothing is sent"
    exit 0
  }
  sleep 30
done
grep -q "^CHAINFIX done" "$MAIN" || { echo "CHAINFIX stop: the main chain is not done after 4 h"; exit 0; }
if [ -n "$(rc f5)" ]; then echo "CHAINROWS f5: already ran, not sent again"; else
  for i in $(seq 1 120); do
    box "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'" || break
    [ "$i" = 1 ] && echo "CHAINROWS wait: a task 1908 job runs or waits (order o939)"
    sleep 20
  done
  bash "$D/chainh.sh" f5 $L/t1891/tree-07f7fdc43340 07f7fdc43340 off,on1 12 \
    "t1891 f5: the halo row fix, the direct voice rows, split off then on, serving's line fabric set" \
    T1891_LOAD=none T1891_TIMEOUT=60 T1891_VOICES=female6,male0,female0,male1 "T1891_KEYS=$KEYS"
fi
r=$(rc f5)
echo "CHAINROWS f5 rc: ${r:-unread} at $(TZ=America/Los_Angeles date +%H:%M) PST"
box "grep -h '\"kind\": \"end\"\|\"kind\": \"pipeline\"\|\"kind\": \"hang\"\|\"kind\": \"error\"' $L/t1891/out/f5/rows.jsonl | cut -c1-420" | head -n 8
[ "${r%% *}" = 0 ] || { echo "CHAINFIX stop: f5 is not clean, nothing more is sent"; exit 0; }
echo "CHAINFIX done (the voice rows job f5 ended)"
