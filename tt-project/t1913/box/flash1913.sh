#!/bin/bash
# Task 1913, on yyz2-d30u08, started only by the box's broker (tt-project/harness/templates/broker-box/send.sh):
# the one device job of the landing head 866e64f2e43c (task 1909's candidate bd1364aa100a on ltx-rt 91b739f8f40b),
# Python of that head on the built tip (build-91b739f8f40b), serving's device parameters (ring, 4352 B payload,
# l1_small 32768, 640 MiB trace region), the voice encoder on one chip per stereo channel (MINIMAX_H3_AUDIO_T_SHARD=0).
#   part 1: task 1909's encoder-only driver, its five saved cases (the fixed shape and the voice's own length,
#           before and after the change), with flash1913.sh's settings so the rows compare with broker job 317;
#   part 2: if time is left, one LightX2V clip (243 frames, 1344x768, 5 forwards) with a voice and first + last
#           pictures, by task 1891's driver (commit 011217676497), arm off. Nothing of it is a speed row.
# No change of the chip clock, no reset.
#   bash flash1913.sh [tag] [again]     tag: the out folder under t1913/out (default land1)
# The same tag sent again goes on: finished cases are not run again, and a finished part 1 leaves only the clip.
# Exit: 0 the five cases and the clip are done, 6 failed, 7 stopped on time or the clip did not fit (send the tag
# again), 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1913
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-91b739f8f40b
F=$S/flash
W=$T/tree-866e64f2e43c
FULL=866e64f2e43c12883bf2a009c649199ad32d643f
SUMS=$Q/tree-866e64f2e43c.sha256
IN=$S/in/voice
DRV=$Q/bin/drive1909.py
KEY=test_t1909proj
CDRV=$Q/bin/drive1891.py
CIN=$Q/in/clip
LORA=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
TAG=${1:-land1}
AGAIN=${2:-}
case $TAG in *[!a-z0-9]* | '') echo "flash1913: tag $TAG: nothing opened"; exit 75 ;; esac
O=$Q/out/$TAG
C=$O/clip

[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "flash1913: not yyz2-d30u08: nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "flash1913: the lane has HOLD or NOT-USABLE: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$SUMS" "$B/build_Release/lib" "$T/venv/bin/python" "$DRV" "$Q/bin/drive1842.py" "$CDRV" "$LORA" \
  "$CIN/male0.wav" "$CIN/first.jpg" "$CIN/last.jpg" "$CIN/prompt.txt" "$T/DONE-build-91b739f8f40b" \
  "$Q/flash1913.sha256" "$Q/in/edge.pt" "$Q/in/par.pt" "$IN/prompt.txt" "$F/ref2va_bf16/config.json" \
  "$T/models/minimax-h3/text_encoder" "$T/models/minimax-h3/vae" "$T/models/minimax-h3/audio_vae" "$T/tmp/job" \
  "$T/cache/jit" "$T/cache/dit"; do
  [ -e "$f" ] || { echo "flash1913: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "flash1913: $W is not $FULL: nothing opened"; exit 75; }
(cd "$W" && sha256sum -c --quiet "$SUMS") || { echo "flash1913: the tree differs from its sums: nothing opened"; exit 75; }
sha256sum -c --quiet "$Q/flash1913.sha256" || { echo "flash1913: a staged file differs from flash1913.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" || exit 75
clipped() { grep -q '"kind": "clip"' "$C/rows.jsonl" 2> /dev/null && [ -e "$C/done-off" ]; }
if [ -e "$O/done" ] && clipped; then echo "flash1913: $TAG is done already: nothing opened"; exit 0; fi
if { [ -e "$O/failed" ] || [ -e "$C/failed-off" ]; } && [ "$AGAIN" != again ]; then echo "flash1913: $TAG failed before (say again to rerun): nothing opened"; exit 75; fi

exec 9> $T/job.lock
flock -n 9 || { echo "flash1913: another job holds job.lock: nothing opened"; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "flash1913: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "flash1913: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
NOW=$(date +%s)
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
left=$((DL - NOW - 15))
[ "$left" -le 555 ] || { DL=$((NOW + 570)); left=555; }
[ "$left" -ge 300 ] || { echo "flash1913: $left s left, 300 wanted: nothing opened"; exit 75; }

PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k $KEY"
cd "$Q/cwd" || exit 75
run_env() {
  local mask=$1
  shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" \
    MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$IN" T1809_MODE=ref \
    T1809_ARM="$TAG" T1809_OVR= T1809_DEADLINE=$((DL - 40)) T1809_SHA=${FULL:0:12} \
    T1809_JOB="${BROKER_JOB_TAG:-$TAG}" T1809_CMP= T1809_FORWARDS=6 T1870_BASE="$Q/bin/drive1842.py" \
    T1909_IN_EDGE="$Q/in/edge.pt" T1909_IN_PAR="$Q/in/par.pt" T1909_SUMS="$SUMS" "$@"
}
STOP=0
PID=
trap 'STOP=1; touch "$O/stop" "$C/stop" 2> /dev/null; [ -z "$PID" ] || kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
hb() { # <run log>: a line every 20 s while the run lives
  while kill -0 $PID 2> /dev/null; do
    sleep 20 &
    wait $! 2> /dev/null
    echo "hb $(($(date +%s) - NOW)) s: $(tail -n 1 "$1" 2> /dev/null | cut -c1-140)"
  done
}
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "flash1913 $TAG starts $(date -u +%FT%TZ): tree ${FULL:0:12} on $(basename $B), load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"

# part 1: the five cases
if [ ! -e "$O/done" ]; then
  rm -f "$O/stop" "$O/stopped" "$O/failed"
  RUNLOG=$O/run-$NOW.log
  run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
  PID=$!
  hb "$RUNLOG"
  wait $PID
  rc=$?
  PID=
  echo "--- first error lines of $RUNLOG"
  grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
  echo "--- rows"
  timeout 20 /usr/bin/python3 -I - "$O/loc.jsonl" 2> /dev/null << 'EOF' | cut -c1-400
import collections, json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
print("kinds", dict(collections.Counter(r.get("kind") for r in rows)))
for r in rows:
    kind = r.get("kind")
    if kind in ("ab", "own", "saved"):
        bad = {k: (v.get("values_differing"), v.get("max_abs")) for k, v in r.items() if isinstance(v, dict) and not v.get("equal")}
        print(kind, r.get("case"), r.get("when") or r.get("arm") or r.get("run"), r.get("against", ""), "all_equal", r.get("all_equal"), bad or "")
    elif kind == "run":
        print("run", r["case"], r["run"], r["new_programs"], [(o["op"], o["padded_in"], o["new_programs"]) for o in r["proj_ops"]])
    elif kind in ("note", "error", "case_done"):
        print(r)
    elif kind == "prov_end":
        print("prov_end cache unchanged", r.get("device_cache_unchanged"), "programs", r.get("programs"))
EOF
  echo "--- last 20 lines"
  tail -n 20 "$RUNLOG" | cut -c1-300
  echo "flash1913 $TAG: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
  [ ! -e "$O/failed" ] || exit 6
  if [ ! -e "$O/done" ]; then
    if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
    exit 6
  fi
else
  echo "flash1913 $TAG: the five cases are done already ($O/done)"
fi

# part 2: one clip, if time is left
[ $STOP = 0 ] || { echo "flash1913 $TAG: stopped before the clip"; exit 7; }
N2=$(date +%s)
left=$((DL - N2 - 15))
if [ "$left" -lt 240 ]; then echo "flash1913 $TAG: the five cases are done; clip not started, $left s left (240 wanted)"; exit 7; fi
mkdir -p "$C" || exit 6
rm -f "$C/stop" "$C/done-off" "$C/failed-off" "$C/error-off.txt"
CLOG=$C/run-$N2.log
CPYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $CDRV -k test_t1891"
clip_env() {
  local mask=$1
  shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" \
    MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_VIDEO_SHIFT=12.0 \
    MINIMAX_H3_AUDIO_SHIFT=3.0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 \
    T1891_ROOT="$C" T1891_IN="$CIN" T1891_LORA="$LORA" T1891_ARM=off T1891_DEADLINE=$((DL - 30)) T1891_TRIES=0 \
    T1891_VOICES=male0 T1891_LOAD=dit,traces T1891_PIPE=0 T1891_CLIPS=1 T1891_SEEDS=42 T1891_WARMUP=0 T1891_TRACE=0 \
    T1891_UNTIMED=1 T1891_FIRST_CLIP_S=120 T1891_MESH=serving "$@"
}
echo "flash1913 $TAG clip starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), $left s"
clip_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $CPYT --timeout=$((left - 5)) > "$CLOG" 2>&1 &
PID=$!
hb "$CLOG"
wait $PID
rc=$?
PID=
echo "--- first error lines of $CLOG"
grep -a -n -m 5 -E "Error|Traceback|FAILED|refus" "$CLOG" | cut -c1-300
echo "--- rows"
grep -a -E "T1891 (ROW|FAILED)" "$CLOG" | sed "s/^.*T1891 /T1891 /" | cut -c1-420 | head -n 40
echo "--- kernels compiled: $(grep -a -c "BuildKernels | compiled" "$CLOG")"
echo "--- last 20 lines"
tail -n 20 "$CLOG" | cut -c1-300
echo "flash1913 $TAG: clip pytest rc $rc after $(($(date +%s) - N2)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
if [ -e "$C/failed-off" ] || grep -q -E '"kind": "(hang|error)"' "$C/rows.jsonl" 2> /dev/null; then exit 6; fi
if clipped && [ $rc = 0 ]; then echo "flash1913 $TAG: the five cases and the clip are done"; exit 0; fi
if [ $rc = 0 ] && grep -q '"kind": "clips_stop"' "$C/rows.jsonl" 2> /dev/null; then
  rm -f "$C/done-off"
  echo "flash1913 $TAG: the clip did not fit after the set-up (clips_stop): send the tag again"
  exit 7
fi
[ $STOP = 0 ] || exit 7
# the test's own time limit fired with no device call timed out or thrown and the mesh closed: stopped on time
if grep -a -q "Failed: Timeout (>" "$CLOG" && grep -a -q "Closing devices in cluster completed" "$CLOG" \
  && ! grep -a -q -E "TT_THROW|TT_FATAL|T1891 FAILED|TIMEOUT" "$CLOG"; then
  echo "flash1913 $TAG: the clip met the test time limit, no device timeout, mesh closed: stopped on time"
  exit 7
fi
exit 6
