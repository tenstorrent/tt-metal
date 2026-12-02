#!/bin/bash
# Task 1135, step 2: ab1135.sh <ex4|c4> [<rc file to wait for>]
# Arm B of the A/B (the authors' HyperFlow run with our loader's rounded weights) for one cell, paired with task
# 1124's run of the same cell (arm A: side branch, exact), then the sheet. One heavy process, nice 19, cores 56-59.
# Waits first for the rc file (the job that saves our loader's weights) and for free host memory.
set -u
CELL=${1:?ex4|c4}; WAIT_RC=${2:-}
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1135
TTP=$ROOT/tt-project/harness/bin/ttp
PY=$ROOT/python_env/bin/python
R=/home/smarton/fasth3/data/t1124
D=/home/smarton/fasth3/data/t1135
OUT=/home/smarton/fasth3/private/adapter-merge
HF=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
IMAGE=(); START=-
case "$CELL" in
    ex4) PAIR=$R/ref-ex4-hf; PROMPT=$R/ex4-prompt.txt; SEED=44; START=$R/ex4-first-448x256.png; IMAGE=(--image "$START") ;;
    c4) PAIR=$R/ref-r1; PROMPT=$R/c4-prompt.txt; SEED=42 ;;
    *) echo "unknown cell $CELL"; exit 2 ;;
esac
B=$D/ab-$CELL-b; A=$D/ab-$CELL-a
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
note() { (cd "$ROOT" && "$TTP" note "$1") >/dev/null 2>&1 || say "note not sent: $1"; }
until_true() {  # until_true <seconds> <what> <command...>
    local end=$(( $(date +%s) + $1 )) what=$2; shift 2
    until "$@"; do
        [ "$(date +%s)" -lt "$end" ] || { say "gave up waiting for $what"; return 1; }
        sleep 20
    done
}
mem_free() { [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 170 ]; }

if [ -n "$WAIT_RC" ]; then until_true 7200 "$WAIT_RC" test -e "$WAIT_RC" || exit 3; fi
n=$(find "$D/ours-hyperflow" -maxdepth 1 -name '*.weight.pt' | wc -l)
tail -n 1 "$D/hash-hyperflow.jsonl" 2>/dev/null | grep -q '"summary": true' && [ "$n" = 312 ] \
    || { say "our loader's weights are not complete ($n of 312 files)"; exit 4; }
mkdir -p "$B" "$A"
if [ ! -e "$B/DONE" ]; then
    cd "$B" || exit 6
    told=; try=0
    grep -q '"stage": "pair", "index": 1,' "$B/progress.jsonl" 2>/dev/null && told=1  # an earlier start sent it
    # The arm is the lowest-priority load on the host. It gives way before memory runs out for the other runs, the
    # kernel stops it first if memory runs out anyway (choom), and it starts again once memory is free: a new start
    # reads its finished forwards back.
    while [ ! -e "$B/DONE" ]; do
        try=$((try + 1))
        [ "$try" -le 6 ] || { say "arm B was stopped for memory 6 times: giving up"; exit 12; }
        until_true 10800 "170 GB of free memory" mem_free || exit 5
        say "arm B $CELL starts (start $try)"
        env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN choom -n 1000 -- nice -n 19 taskset -c 56-59 "$R/venv-ref/bin/python" -I "$T/ab1135.py" r1 \
            --out "$B" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --weights "$HF" \
            --num-frames 124 --seed "$SEED" --threads 4 "${IMAGE[@]}" --ours-dir "$D/ours-hyperflow" --pair "$PAIR" --name b &
        pid=$!
        gave=; peak=0
        while kill -0 "$pid" 2>/dev/null; do
            if [ -z "$told" ]; then  # the first number the minute it exists: forward 1 has the same input in both arms
                row=$(grep '"stage": "pair", "index": 1,' "$B/progress.jsonl" 2>/dev/null | tail -n 1)
                [ -n "$row" ] && { told=1; note "A/B $CELL forward 1 (same input in both arms; ours = our loader's rounded weights, against the authors' side branch): $row; clip of arm B about 3 h after its start; rows in $B/progress.jsonl"; }
            fi
            now=$(awk '/VmHWM/ {print int($2 / 1048576)}' "/proc/$pid/status" 2>/dev/null)
            [ -n "$now" ] && peak=$now
            if [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt 30 ]; then
                say "host memory under 30 GB: arm B gives way to the other runs"; gave=1; kill "$pid"; break
            fi
            sleep 5
        done
        wait "$pid"; rc=$?
        say "arm B start $try ended rc=$rc, its peak memory $peak GB"
        [ "$rc" = 0 ] && [ -e "$B/DONE" ] && break
        if [ -n "$gave" ] || [ "$rc" = 137 ]; then  # 137: the kernel stopped it for memory
            say "arm B was stopped for memory; it starts again once 170 GB is free"; sleep 120; continue
        fi
        say "arm B failed rc=$rc"; tail -n 5 "$B/run.log"; exit 7
    done
fi
say "arm B $CELL done"
until_true 14400 "$PAIR/DONE" test -e "$PAIR/DONE" || exit 8
# arm A's lossless frames and export, copied so the sheet does not depend on task 1124 keeping them
[ -e "$A/DONE" ] || { rm -rf "$A/frames" && cp -r "$PAIR/frames" "$A/frames" && cp "$PAIR/r1.mp4" "$A/a.mp4" \
    && cp "$PAIR/record.json" "$PAIR/run.log" "$A/" && touch "$A/DONE"; } || { say "copy of arm A failed"; exit 9; }
cd "$D" || exit 6
EXTRA=()  # the authors' LightX2V run of the same cell (task 1124's), for the sharpness lines only
[ "$CELL" = ex4 ] && [ -e "$R/ref-ex4-lx/DONE" ] && EXTRA=("LightX2V authors=$R/ref-ex4-lx/frames")
TZ=America/Los_Angeles nice -n 19 taskset -c 56-59 "$PY" -I "$T/sheet1135.py" "$CELL" "$A" "$B" "$PAIR" "$OUT" "$START" "${EXTRA[@]}" \
    || { say "sheet failed"; exit 10; }
note "A/B $CELL: both clips exist, sheet and numbers in $OUT (SHEET-$CELL.txt); the look at the crops comes with the next run of the task"
say "ab1135 $CELL ends"
