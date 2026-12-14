#!/bin/bash
# t1891: the fix's device rows, one broker job at a time through chainh.sh (the kit's send.sh run).
# Stops at the first job that is not clean: its rc file on the box does not start with 0 (a hang or an error), or an
# arm ran fewer clips than the job needs (f1, broker job 274, ended rc 0 with 0 clips: a cold kernel cache). Nothing
# more is sent then. A tag whose rc file exists is not sent again, so a relaunch resumes.
# Python tree: tree-07f7fdc43340 (the fix). Kernel sources: tree-c1386094baad, the same files (diff -rq: only COMMIT
# and models/tt_dit/layers/audio_ops.py differ), because the kernel cache is keyed by the kernel tree's path and that
# path is warm (g7: 0 kernels compiled; f1 on the new path: 440).
# Every job is sent quiet (the kit's quiet.sh pauses FastH3's own CPU renders for the job): f1 and f1b went without it
# and task 1895's two renders took the set-up from 164 s to 403 s (load 40), so f1b's first clip met the 555 s limit
# (rc 6, a broker reset, no hang). The first clip starts only with 160 s left, so a slow box ends 7, not 6.
# Task 1908's device jobs go first (order o939): nothing is sent while one of its jobs runs or waits.
# usage: chainfix.sh
set -u
D=$(cd "$(dirname "$0")" && pwd)
L=/mnt/raid/smarton/fasth3-d30u08
T=$L/t1891/tree-07f7fdc43340
SEQ="T1891_LOAD=dit,traces T1891_TIMEOUT=60 T1891_SEEDS=41,42,42,42,43 T1891_VOICES=female6,male0,male0,female0,male1 T1891_UNTIMED=1 T1891_FIRST_CLIP_S=160"
KEYS="TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,T1891_KEEP=1,T1891_NEWVOICE=1,T1891_TAIL=40,T1891_TAIL_WHOLE=0,TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh,TT_METAL_KERNEL_PATH=$L/t1891/tree-c1386094baad"
rc() { timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $L/t1891/rc/$1" 2>/dev/null; }
clips() { # the lowest clip count over the job's arms (0 with no clips_end row)
  timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
    "grep -h -o '\"kind\": \"clips_end\", \"clips\": [0-9]*' $L/t1891/out/$1/rows.jsonl | grep -o '[0-9]*\$' | sort -n | head -1" 2>/dev/null
}
clean() { # <tag> <arms> <least clips per arm>
  local r c n
  r=$(rc "$1"); c=$(clips "$1")
  n=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "grep -c clips_end $L/t1891/out/$1/rows.jsonl" 2>/dev/null)
  echo "CHAINFIX $1 rc: ${r:-unread}, arms ended ${n:-0} of $2, least clips ${c:-0} of $3, at $(TZ=America/Los_Angeles date +%H:%M) PST"
  [ "${r%% *}" = 0 ] && [ "${n:-0}" -ge "$2" ] && [ "${c:-0}" -ge "$3" ]
}
wait1908() {
  local i
  for i in $(seq 1 120); do
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
      "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'" || return 0
    [ "$i" = 1 ] && echo "CHAINFIX wait: a task 1908 job runs or waits (order o939)"
    sleep 20
  done
}
job() { # <tag> <arms> <quiet 0|1> <clips> <least clips per arm> <mesh> <title>
  local narms
  narms=$(echo "$2" | tr , '\n' | grep -c .)
  if [ -n "$(rc "$1")" ]; then echo "CHAINFIX $1: already ran, not sent again"; else
    wait1908
    CHAINH_QUIET=$3 bash "$D/chainh.sh" "$1" $T 07f7fdc43340 "$2" 0 "$7" $SEQ T1891_CLIPS=$4 "T1891_KEYS=$KEYS,T1891_MESH=$6"
  fi
  clean "$1" "$narms" "$5" || { echo "CHAINFIX stop: $1 is not clean, nothing more is sent"; exit 0; }
}
job f1c on1 1 18 18 serving "t1891 f1c: the halo row fix, split on, ring fabric with serving's 4352 B set (where it hung at clip 3), the 18-clip sequence"
job f3 off,on1 1 5 3 line "t1891 f3: the halo row fix, split off then on, serving's line fabric set, up to 5 clips each: byte equality and voice encode seconds"
job f2 on1 1 18 18 line "t1891 f2: the halo row fix, split on, serving's line fabric set, the 18-clip sequence that hung"
job f2b on1 1 18 18 line "t1891 f2b: the halo row fix, split on, serving's line fabric set, the 18-clip sequence, second job"
job f4 on1 1 18 18 line8k "t1891 f4: the halo row fix, split on, line fabric with the 8192 B payload, the 18-clip sequence"
echo "CHAINFIX done"
