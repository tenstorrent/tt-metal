#!/bin/bash
# Task 1902, on yyz2-d30u08, started only by the box's broker (tt-project/harness/templates/broker-box/send.sh):
# one encoder-only job that taps the voice encoder layer by layer for the saved 60800-sample case, in the fixed shape
# (604 hops) and at own length, with the encoder on one chip per stereo channel (MINIMAX_H3_AUDIO_T_SHARD=0).
# Tree 0ef5cfaa8ead as staged by task 1886; no decode, no denoise, no change of the chip clock, no reset.
#   bash flash1902.sh [tag] [again]     tag: the out folder under t1902/out (default loc1)
# Exit: 0 done, 6 failed, 7 stopped on time (SIGTERM), 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1902
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
F=$S/flash
W=$T/tree-0ef5cfaa8ead
FULL=0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8
SUMS=$T/t1886/tree-0ef5cfaa8ead.changed.sha256
IN=$S/in/voice
DRV=$Q/bin/drive1902.py
KEY=test_t1902loc
TAG=${1:-loc1}
AGAIN=${2:-}
case $TAG in *[!a-z0-9]* | '') echo "flash1902: tag $TAG: nothing opened"; exit 75 ;; esac
O=$Q/out/$TAG

[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "flash1902: not yyz2-d30u08: nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "flash1902: the lane has HOLD or NOT-USABLE: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$SUMS" "$B/build_Release/lib" "$T/venv/bin/python" "$DRV" "$Q/bin/drive1842.py" \
  "$Q/bin/vae_audio_mod.py" "$Q/flash1902.sha256" "$Q/in/randn60800.pt" "$IN/prompt.txt" "$F/ref2va_bf16/config.json" \
  "$T/models/minimax-h3/text_encoder" "$T/models/minimax-h3/vae" "$T/models/minimax-h3/audio_vae" "$T/tmp/job" \
  "$T/cache/jit" "$T/cache/dit"; do
  [ -e "$f" ] || { echo "flash1902: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "flash1902: $W is not $FULL: nothing opened"; exit 75; }
(cd "$W" && sha256sum -c --quiet "$SUMS") || { echo "flash1902: the tree differs from its sums: nothing opened"; exit 75; }
sha256sum -c --quiet "$Q/flash1902.sha256" || { echo "flash1902: a staged file differs from flash1902.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" || exit 75
[ ! -e "$O/done" ] || { echo "flash1902: $TAG is done already: nothing opened"; exit 0; }
if [ -e "$O/failed" ] && [ "$AGAIN" != again ]; then echo "flash1902: $TAG failed before (say again to rerun): nothing opened"; exit 75; fi

exec 9> $T/job.lock
flock -n 9 || { echo "flash1902: another job holds job.lock: nothing opened"; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "flash1902: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "flash1902: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
NOW=$(date +%s)
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
left=$((DL - NOW - 15))
[ "$left" -le 555 ] || { DL=$((NOW + 570)); left=555; }
[ "$left" -ge 300 ] || { echo "flash1902: $left s left, 300 wanted: nothing opened"; exit 75; }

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
    T1902_IN="$Q/in/randn60800.pt" T1902_SUMS="$SUMS" "$@"
}
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "flash1902 $TAG starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID
rc=$?
echo "--- first error lines of $RUNLOG"
grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- rows"
timeout 20 /usr/bin/python3 -I - "$O/loc.jsonl" 2> /dev/null << 'EOF' | cut -c1-700
import collections, json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
print("kinds", dict(collections.Counter(r.get("kind") for r in rows)))
for r in rows:
    if r.get("kind") in ("plain", "ab", "hooked", "note", "error"):
        print({k: v for k, v in r.items() if not k.endswith("sha256") and k not in ("against", "notes")})
    if r.get("kind") == "first":
        print({k: v for k, v in r.items() if k not in ("order", "ch1_differing", "ch0_differing")})
EOF
echo "--- last 20 lines"
tail -n 20 "$RUNLOG" | cut -c1-300
echo "flash1902 $TAG: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
[ ! -e "$O/done" ] || exit 0
[ ! -e "$O/failed" ] || exit 6
if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
exit 6
