#!/bin/bash
# tt-project/t1886/flash1886.sh <cell> <before|after> [again]: one device job of task 1886 on yyz2-d30u08. It is the
# command that templates/broker-box/job.sh runs for tt-buddy's broker (no direct device job; message id 5651).
# HyperFlow H3 Flash with a reference voice (ref2va), 6 forwards, 243 frames, 1344x768, one pass
# (MINIMAX_H3_LOWRES_STEPS=0), H3_SOL_ATTN=0, seeds 42-44 from the same noise on both sides, one model load.
#   side before: tree-cfce12888e58. side after: tree-759b1ee379de (only Flash encodes the reference voice at its own length).
#   cell ref: arm c of tt-project/t1842/job1842.sh (drive1842.py -k test_t1809, inputs fasth3-t1793/in/voice, two
#             untimed clips of seed 41 first).
#   cell fl:  arm v6 of tt-project/t1870/arm1870.sh without its forward dump (drive1886fl.py -k test_t1886 runs
#             drive1842.py as drive1870.py does; the hedgehog inputs of t1870, read in place; one untimed clip of
#             seed 41 first).
# Output, <lane>/t1886/out/<side>/<cell>: results.jsonl, setup.jsonl, run-<epoch>.log,
#   s<seed>/{frames.yuv,audio.wav,audio.npy,done}, and the markers done | failed (+ error.txt) | stopped.
#   Side after is set against side before when that one is done (T1809_CMP before=<folder>: psnr_y and the sound's
#   cos per seed, in the row's "against"); cell ref also against task 1842's arm c of the before tree (t1842c).
# Codes: 0 done (also: done already); 7 stopped on time, send again (seeds with s<seed>/done are kept); 75 nothing
#   opened; 6 failed. A cell that failed is not run again (75) unless the third word is `again`.
set -u
CELL=${1:?cell}
SIDE=${2:?side}
AGAIN=${3:-}
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1886
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
F=$S/flash
case $SIDE in
  before) W=$T/tree-cfce12888e58 FULL=cfce12888e58c3c4ad3cd104fcbef91d12ac13e3 SUMS=$T/tree-cfce12888e58.changed.sha256 ;;
  after) W=$T/tree-759b1ee379de FULL=759b1ee379de275fd32666144c8dac89e23bd5d5 SUMS=$Q/tree-759b1ee379de.changed.sha256 ;;
  ab | ab0 | par | par0) W=$T/tree-759b1ee379de FULL=759b1ee379de275fd32666144c8dac89e23bd5d5 SUMS=$Q/tree-759b1ee379de.changed.sha256 ;; # both pad policies in one process: drive1886ab.py
  # task 1892, the landed commit: the shard-edge lengths of the voice encoder (drive1886par.py with its own lengths)
  edge0a | edge0b | edge | edges) W=$T/tree-0ef5cfaa8ead FULL=0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8 SUMS=$Q/tree-0ef5cfaa8ead.changed.sha256 ;;
  *) echo "flash1886: no side $SIDE (before, after, ab, ab0, par, par0, edge0a, edge0b, edge, edges)"; exit 2 ;;
esac
case $CELL in
  ref) IN=$S/in/voice DRV=$Q/bin/drive1842.py KEY=test_t1809 ;;
  fl) IN=$T/t1870/in/hedgehog DRV=$Q/bin/drive1886fl.py KEY=test_t1886 ;;
  *) echo "flash1886: no cell $CELL (ref, fl)"; exit 2 ;;
esac
SHARD= # ab0: the voice encoder not split across chips (MINIMAX_H3_AUDIO_T_SHARD=0), else the preset's own
case $SIDE in
  ab0 | par0 | edge0a | edge0b) SHARD=MINIMAX_H3_AUDIO_T_SHARD=0 ;;
  edge | edges) SHARD=MINIMAX_H3_AUDIO_T_SHARD=1 ;; # task 1892: the split on by its key, whatever the preset says
esac
if [ $SIDE = ab ] || [ $SIDE = ab0 ]; then
  [ $CELL = ref ] || { echo "flash1886: side ab has cell ref only"; exit 2; }
  DRV=$Q/bin/drive1886ab.py KEY=test_t1886ab
fi
if [ $SIDE = par ] || [ $SIDE = par0 ]; then # the voice encoder alone against the authors' on CPU: drive1886par.py
  [ $CELL = ref ] || { echo "flash1886: side par has cell ref only"; exit 2; }
  DRV=$Q/bin/drive1886par.py KEY=test_t1886par
fi
# Task 1892: hops 75, 76, 77 (one unaligned), 151, 152 | 153, 531, 532, 533, 603 around the 76-hop shard edges of
# the split (608 hops / 8), each list with the longest length 483200 (604 hops). A new own-length shape costs about
# 50 s of programs, so the split-off sides take 5 new shapes each; side edge has the split on (shapes 80, 152, 160,
# 536); side edges tries the own length under 64 hops with the split on (56, 48, 40 hops and 1 hop), last.
LENS= SMALLB=
case $SIDE in
  edge0a) LENS=T1886_LENGTHS=60000,60800,60801,61600,120800,121600,483200 ;;
  edge0b) LENS=T1886_LENGTHS=122400,424800,425600,426400,482400,483200 ;;
  edge) LENS=T1886_LENGTHS=60000,60800,60801,61600,120800,121600,122400,424800,425600,426400,482400,483200 ;;
  edges) LENS=T1886_LENGTHS=483200,44800,38400,32000,800 SMALLB=T1886_SMALL_B=1 ;;
esac
if [ -n "$LENS" ]; then
  [ $CELL = ref ] || { echo "flash1886: side $SIDE has cell ref only"; exit 2; }
  DRV=$Q/bin/drive1886par.py KEY=test_t1886par
fi
O=$Q/out/$SIDE/$CELL
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "flash1886: not yyz2-d30u08: nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "flash1886: HOLD or NOT-USABLE: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$SUMS" "$B/build_Release/lib" "$T/venv/bin/python" "$DRV" "$Q/bin/drive1842.py" \
  "$Q/flash1886.sha256" "$IN/prompt.txt" "$IN/first.png" "$IN/last.png" "$IN/voice.wav" "$F/ref2va_bf16/config.json" \
  "$F/fl2va_bf16/config.json" "$T/models/minimax-h3/text_encoder" "$T/models/minimax-h3/vae" \
  "$T/models/minimax-h3/audio_vae" "$T/tmp/job" "$T/cache/jit" "$T/cache/dit"; do
  [ -e "$f" ] || { echo "flash1886: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "flash1886: $W is not $FULL: nothing opened"; exit 75; }
(cd "$W" && sha256sum -c --quiet "$SUMS") || { echo "flash1886: $W differs from $SUMS: nothing opened"; exit 75; }
sha256sum -c --quiet "$Q/flash1886.sha256" || { echo "flash1886: a driver or an input differs from flash1886.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" || exit 75
[ ! -e "$O/done" ] || { echo "flash1886 $CELL $SIDE: done already: nothing opened"; exit 0; }
if [ -e "$O/failed" ] && [ "$AGAIN" != again ]; then
  echo "flash1886 $CELL $SIDE: it failed before ($(head -c 200 "$O/failed" | tr '\n' ' ')): nothing opened; the third word again runs it once more"
  exit 75
fi
if [ $CELL = ref ]; then # as job1842.sh; arm1870.sh takes no lock
  exec 9> $T/job.lock
  flock -n 9 || { echo "flash1886: another job holds job.lock: nothing opened"; exit 75; }
fi
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "flash1886: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "flash1886: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
NOW=$(date +%s)
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
left=$((DL - NOW - 15))
[ "$left" -le 555 ] || { DL=$((NOW + 570)); left=555; }
[ "$left" -ge 300 ] || { echo "flash1886: $left s left, 300 wanted: nothing opened"; exit 75; }
# the clips this job is set against, from the same noise
CMP=
case $SIDE in ab | ab0) CMP="after=$Q/out/after/$CELL" ;; esac
if [ $SIDE = after ]; then
  if [ -e "$Q/out/before/$CELL/done" ]; then CMP="before=$Q/out/before/$CELL"; else echo "flash1886: side before of cell $CELL is not done: these rows carry no compare against it"; fi
fi
X=$T/t1842/out/tree-cfce12888e58/c
if [ $CELL = ref ] && [ -e "$X/done" ]; then CMP="$CMP t1842c=$X"; fi
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k $KEY"
cd "$Q/cwd" || exit 75
run_env() { # run_env <mask assignment or empty> <command ...>: only in a subshell (`&` or a pipe), it execs
  local mask=$1
  shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask $SHARD MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" MINIMAX_H3_DYNAMIC_LENGTH=0 \
    LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$IN" T1809_MODE=ref \
    T1809_ARM="$CELL-$SIDE" T1809_OVR= T1809_DEADLINE=$((DL - 40)) T1809_SHA=${FULL:0:12} \
    T1809_JOB="${BROKER_JOB_TAG:-$CELL-$SIDE}" "T1809_CMP=$CMP" T1809_FORWARDS=6 T1870_BASE="$Q/bin/drive1842.py" \
    T1886_SEEDS=42,43,44 $LENS $SMALLB "$@"
}
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "flash1886 $CELL $SIDE (tree ${FULL:0:12}, 6 forwards, seeds 42-44, against: ${CMP:-nothing}) starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: $(ls -d "$O"/s4[234]/done 2> /dev/null | wc -l) of 3 seeds done; $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID
rc=$?
echo "--- first error lines of $RUNLOG"
grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- load, stops, packed sequence, capturing trace"
grep -E "T1809 (loaded|stops|FAILED)|packed sequence|capturing trace" "$RUNLOG" | cut -c1-400 | head -n 30
echo "--- rows of $O/results.jsonl"
timeout 20 /usr/bin/python3 -I - "$O/results.jsonl" 2> /dev/null << 'EOF' | cut -c1-600
import json
import sys

for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "error":
        print("SUM error", r.get("where"), str(r.get("error"))[:300])
        continue
    ag = {}
    for name, v in (r.get("against") or {}).items():
        s = (v or {}).get("sound") or {}
        ag[name] = v and {"same": v.get("same"), "psnr_y": v.get("psnr_y"), "mean": v.get("mean"),
                          "sound_same": s.get("same"), "sound_cos": s.get("cos"), "sound_max": s.get("max")}
    print("SUM", r.get("kind"), "seed", r.get("seed"), "job", r.get("job"), "wall_s", r.get("wall_s"), "seq", r.get("seq"),
          "sha", r.get("sha"), "sound", json.dumps(r.get("sound")), "against", json.dumps(ag))
EOF
echo "--- last 12 lines"
tail -n 12 "$RUNLOG" | cut -c1-300
echo "flash1886 $CELL $SIDE: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
[ ! -e "$O/done" ] || exit 0
[ ! -e "$O/failed" ] || exit 6
if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
exit 6
