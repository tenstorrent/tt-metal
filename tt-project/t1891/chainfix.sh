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
clean() { # <tag> <arms> <least clips per arm>; ENDKIND: the row that ends an arm (clips_end, or end for a job of direct encodes)
  local r c n
  r=$(rc "$1"); c=$(clips "$1")
  n=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "grep -c '\"kind\": \"$ENDKIND\"' $L/t1891/out/$1/rows.jsonl" 2>/dev/null)
  echo "CHAINFIX $1 rc: ${r:-unread}, arms ended ${n:-0} of $2, least clips ${c:-0} of $3, at $(TZ=America/Los_Angeles date +%H:%M) PST"
  [ "${r%% *}" = 0 ] && [ "${n:-0}" -ge "$2" ] && [ "${c:-0}" -ge "$3" ]
}
wait1908() { # task 1908 goes first (message id 6005: it should not wait in the queue): send only after two reads
  # 40 s apart show no job of its kit folder running or waiting, so its chain has time to send its next job
  # (broker job 320 of this chain went in between two of its jobs and its job c2 waited 8 minutes)
  local i r clear=0
  for i in $(seq 1 360); do
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
      "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'"; r=$?
    if [ $r = 0 ]; then
      [ $clear = 0 ] && [ "$i" = 1 ] && echo "CHAINFIX wait: a task 1908 job runs or waits (order o939)"; clear=0; sleep 20
    elif [ $r = 1 ]; then
      clear=$((clear + 1)); [ $clear -ge 2 ] && return 0; sleep 40
    else # the queue was not read (ssh): not a clear read
      clear=0; sleep 20
    fi
  done
}
job() { # <tag> <arms> <quiet 0|1> <clips> <least clips per arm> <mesh> <title>; TRIES: direct encodes per arm
  local narms t i r
  narms=$(echo "$2" | tr , '\n' | grep -c .)
  for i in "" r2 r3; do
    t=$1$i
    if [ -n "$(rc "$t")" ]; then echo "CHAINFIX $t: already ran, not sent again"; else
      wait1908
      CHAINH_QUIET=$3 bash "$D/chainh.sh" "$t" $T 07f7fdc43340 "$2" $TRIES "$7" $SEQ T1891_CLIPS=$4 "T1891_KEYS=$KEYS,T1891_MESH=$6"
    fi
    clean "$t" "$narms" "$5" && return 0
    # only a job its own script stopped on time goes again (a cold kernel cache: f3's first arm compiled 1032 kernels
    # for the line fabric and met the test limit, rc 6, a broker reset, no hang; job1891.sh now ends such an arm 7 and
    # leaves cold-<arm>), or one the broker stopped (the stop file). Anything else stops the chain.
    r=$(rc "$t")
    [ "${r%% *}" = 7 ] && timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "ls $L/t1891/out/$t/ | grep -q -E '^(cold-|stop$)'" \
      || { echo "CHAINFIX stop: $t is not clean, nothing more is sent"; exit 0; }
    echo "CHAINFIX $t was stopped on time before its clips (a cold kernel cache or a stop): the same job goes again"
  done
  echo "CHAINFIX stop: $1 did not end in 3 jobs, nothing more is sent"; exit 0
}
warm() { # <tag> <mesh> <title>: a kernel cache job (split off, one clip). It is clean with 0 clips too (w1, broker
  # job 300: the sound decode's kernels took 307 s cold, so no clip fitted, rc 0); then <tag>b runs the clip.
  job "$1" off 1 1 0 "$2" "$3"
  [ "$(clips "$1")" -ge 1 ] 2>/dev/null || job "${1}b" off 1 1 1 "$2" "$3 (second job: the first ended before its clip)"
}
ENDKIND=clips_end; TRIES=0
job f1c on1 1 18 18 serving "t1891 f1c: the halo row fix, split on, ring fabric with serving's 4352 B set (where it hung at clip 3), the 18-clip sequence"
warm w1 line "t1891 w1: serving's line fabric set, split off, one clip: the kernel cache for the line fabric"
# f3b (broker job 309) ran clean with 0 clips: half the job each left an arm 102 s after its 163 s set-up, under the
# 160 s first-clip reserve. f3c: the first arm gets 285 s and a 75 s reserve (one clip), the second the rest (two).
SEQ="$SEQ T1891_FIRST_CLIP_S=75 T1891_ARM_S=285" job f3c off,on1 1 3 1 line "t1891 f3c: the halo row fix, split off then on in one job, serving's line fabric set: byte equality of the first clip and its voice rows"
# f2 (broker job 320) ended rc 0 with 17 clean clips: on the line fabric a clip takes 14.3 s (12.9 s on ring), and the
# 18th had 86 s left of the 95 s the driver wants before a clip. No hang. It counts with 17; f2c and f2b end their
# arm 8 s before the kit's budget instead of 30 (T1891_DL_SLACK), which gives the 18th clip room.
job f2 on1 1 18 17 line "t1891 f2: the halo row fix, split on, serving's line fabric set, the 18-clip sequence that hung"
SEQ="$SEQ T1891_DL_SLACK=8" job f2c on1 1 18 18 line "t1891 f2c: the halo row fix, split on, serving's line fabric set, the 18-clip sequence, with room for clip 18"
SEQ="$SEQ T1891_DL_SLACK=8" job f2b on1 1 18 18 line "t1891 f2b: the halo row fix, split on, serving's line fabric set, the 18-clip sequence, second job"
warm w8 line8k "t1891 w8: line fabric with the 8192 B payload, split off, one clip: the kernel cache for that set"
warm w8b line8k "t1891 w8b: line fabric with the 8192 B payload, split off, one clip: the clip's own kernels (as w1b after w1)"
# f4 counts with 17 too (a late kernel compile costs a clip): the row asked of this set is that it still runs clean
SEQ="$SEQ T1891_DL_SLACK=8" job f4 on1 1 18 17 line8k "t1891 f4: the halo row fix, split on, line fabric with the 8192 B payload, the 18-clip sequence"
# the direct voice rows (the jobs above carry clip and sound shas only): 12 encodes per arm, no model loaded
ENDKIND=end; TRIES=12
SEQ="T1891_LOAD=none T1891_TIMEOUT=60 T1891_VOICES=female6,male0,female0,male1"
job f5 off,on1 1 0 0 line "t1891 f5: the halo row fix, the direct voice rows, split off then on, serving's line fabric set"
echo "CHAINFIX done"
