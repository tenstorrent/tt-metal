#!/bin/bash
# Task 1909, on yyz2-d30u08, started only by the box's broker (tt-project/harness/templates/broker-box/send.sh):
# one encoder-only job for the candidate bd1364aa100a (pre_block.proj of the voice encoder with one matmul
# configuration): per saved case the fixed shape (604 hops) and the voice's own length, before and after the change,
# with the encoder on one chip per stereo channel (MINIMAX_H3_AUDIO_T_SHARD=0, what serving runs) and serving's
# device parameters (the driver's mesh row). No decode, no denoise, no change of the chip clock, no reset.
#   bash flash1909.sh [tag] [again]     tag: the out folder under t1909/out (default proj1)
# A job that stopped on time is sent again with the same tag: finished cases are not run again.
# Exit: 0 done, 6 failed, 7 stopped on time (SIGTERM), 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1909
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
F=$S/flash
W=$T/tree-bd1364aa100a
FULL=bd1364aa100ab41103efe0d07ba114729329fbc7
SUMS=$Q/tree-bd1364aa100a.sha256
IN=$S/in/voice
DRV=$Q/bin/drive1909.py
KEY=test_t1909proj
TAG=${1:-proj1}
AGAIN=${2:-}
case $TAG in *[!a-z0-9]* | '') echo "flash1909: tag $TAG: nothing opened"; exit 75 ;; esac
O=$Q/out/$TAG

[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "flash1909: not yyz2-d30u08: nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "flash1909: the lane has HOLD or NOT-USABLE: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$SUMS" "$B/build_Release/lib" "$T/venv/bin/python" "$DRV" "$Q/bin/drive1842.py" \
  "$Q/flash1909.sha256" "$Q/in/edge.pt" "$Q/in/par.pt" "$IN/prompt.txt" "$F/ref2va_bf16/config.json" \
  "$T/models/minimax-h3/text_encoder" "$T/models/minimax-h3/vae" "$T/models/minimax-h3/audio_vae" "$T/tmp/job" \
  "$T/cache/jit" "$T/cache/dit"; do
  [ -e "$f" ] || { echo "flash1909: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "flash1909: $W is not $FULL: nothing opened"; exit 75; }
(cd "$W" && sha256sum -c --quiet "$SUMS") || { echo "flash1909: the tree differs from its sums: nothing opened"; exit 75; }
sha256sum -c --quiet "$Q/flash1909.sha256" || { echo "flash1909: a staged file differs from flash1909.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" || exit 75
[ ! -e "$O/done" ] || { echo "flash1909: $TAG is done already: nothing opened"; exit 0; }
if [ -e "$O/failed" ] && [ "$AGAIN" != again ]; then echo "flash1909: $TAG failed before (say again to rerun): nothing opened"; exit 75; fi

exec 9> $T/job.lock
flock -n 9 || { echo "flash1909: another job holds job.lock: nothing opened"; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "flash1909: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "flash1909: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
NOW=$(date +%s)
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
left=$((DL - NOW - 15))
[ "$left" -le 555 ] || { DL=$((NOW + 570)); left=555; }
[ "$left" -ge 300 ] || { echo "flash1909: $left s left, 300 wanted: nothing opened"; exit 75; }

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
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "flash1909 $TAG starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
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
echo "flash1909 $TAG: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
[ ! -e "$O/done" ] || exit 0
[ ! -e "$O/failed" ] || exit 6
if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
exit 6
