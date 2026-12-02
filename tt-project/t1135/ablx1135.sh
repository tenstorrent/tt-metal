#!/bin/bash
# Task 1135, step 2 for LightX2V: ablx1135.sh [<rc file to wait for>]
# The A/B of the hedgehog (cell ex4, seed 44) with the LightX2V fl2v 4-step v1.3 adapter. Arm A is task 1124's run
# ref-ex4-lx (the authors' pipeline, the adapter as a side branch: exact); arm B is the same run with our loader's
# rounded bf16 weights. The sheet's cell name is ex4lx; the rule for the look is RULE-ex4lx.txt.
# One heavy process at a time, nice 19, cores 56-59:
#   1  save our loader's LightX2V weights (merge1135.py hash with the dump on: 38 G in the data folder)
#   2  arm B, about 1.8 h; the saved weights are deleted as soon as its clip exists
#   3  the sheet; the lossless frames of both arms are deleted once it is written
set -u
WAIT_RC=${1:-}
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1135
TREE=$ROOT/tt-project/worktrees/t1135
TTP=$ROOT/tt-project/harness/bin/ttp
PY=$ROOT/python_env/bin/python
R=/home/smarton/fasth3/data/t1124
D=/home/smarton/fasth3/data/t1135
OUT=/home/smarton/fasth3/private/adapter-merge
LX=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
BASE=/home/smarton/models/minimax-h3/transformer
PAIR=$R/ref-ex4-lx; PROMPT=$R/ex4-prompt.txt; SEED=44; START=$R/ex4-first-448x256.png
B=$D/ab-ex4lx-b; A=$D/ab-ex4lx-a
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
note() { (cd "$ROOT" && "$TTP" note "$1") >/dev/null 2>&1 || say "note not sent: $1"; }
result() { (cd "$ROOT" && "$TTP" progress report result "$1") >/dev/null 2>&1 || true; }  # a finished unit, counted
until_true() {  # until_true <seconds> <what> <command...>
    local end=$(( $(date +%s) + $1 )) what=$2; shift 2
    until "$@"; do
        [ "$(date +%s)" -lt "$end" ] || { say "gave up waiting for $what"; return 1; }
        sleep 20
    done
}
mem_free() { [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 170 ]; }

if [ -n "$WAIT_RC" ]; then until_true 14400 "$WAIT_RC" test -e "$WAIT_RC" || exit 3; fi
# the LightX2V weight table, if the job before this one finished it: its one-line reading, the minute it exists
line=$(grep -m 1 '^  LightX2V fl2v 4-step v1.3: ' "$OUT/TABLE.txt" 2>/dev/null)
case "$line" in
    ''|*'not measured yet'*) say "no LightX2V reading in $OUT/TABLE.txt yet" ;;
    *) result "LightX2V weight table written"
       note "t1135 LightX2V weight table done ($OUT/TABLE.txt), its reading as the script wrote it, no verdict:$line" ;;
esac
# the 8 weights the table job kept whole are read by its last stage only: gone once it ended well
if [ -n "$WAIT_RC" ] && [ "$(cat "$WAIT_RC" 2>/dev/null)" = 0 ] && [ -d /home/smarton/fasth3/data/t1135/hash-lightx2v.jsonl.keep ]; then
    gb=$(du -sxBG /home/smarton/fasth3/data/t1135/hash-lightx2v.jsonl.keep | cut -f1)
    rm -r /home/smarton/fasth3/data/t1135/hash-lightx2v.jsonl.keep \
        && note "t1135: the LightX2V table job ended; deleted /home/smarton/fasth3/data/t1135/hash-lightx2v.jsonl.keep, $gb freed"
fi
[ -e "$A/DONE" ] || { say "arm A's files are not in $A"; exit 9; }
mkdir -p "$B"
if [ ! -e "$B/DONE" ]; then
    # 1  our loader's weights, every one saved whole
    if ! tail -n 1 "$D/dump-lightx2v.jsonl" 2>/dev/null | grep -q '"summary": true'; then
        say "saving our loader's LightX2V weights"
        nice -n 19 taskset -c 56-59 env MERGE1135_THREADS=4 MERGE1135_DUMP=lightx2v MERGE1135_KEEP= "$PY" -I "$T/merge1135.py" \
            hash "$TREE" lightx2v "$LX" "$BASE" "$D/dump-lightx2v.jsonl.part" 2>&1 | grep -vE '^\s*$|ttnn.CONFIG|Config\{' || true
        tail -n 1 "$D/dump-lightx2v.jsonl.part" 2>/dev/null | grep -q '"summary": true' || { say "saving the weights failed"; exit 4; }
        mv "$D/dump-lightx2v.jsonl.part" "$D/dump-lightx2v.jsonl"
    fi
    summary=$(tail -n 1 "$D/dump-lightx2v.jsonl")
    say "weights saved: $summary"
    result "our loader's LightX2V weights saved"
    n=$(find "$D/ours-lightx2v" -maxdepth 1 -name '*.weight.pt' | wc -l)
    targets=$(echo "$summary" | sed -n 's/.*"merged_targets": \([0-9]*\).*/\1/p')
    # arm B stands for our loader only if every pair of the file is merged by it and every merged weight has a file
    [ -n "$targets" ] && [ "$n" = "$targets" ] \
        && echo "$summary" | grep -q '"official_not_merged": \[\], "merged_not_official": \[\]' \
        || { say "our loader's weights do not cover the adapter: $n files, $targets merged"; exit 4; }
    if [ -s "$D/hash-lightx2v.jsonl" ]; then  # the table job's load against this one: the same bits (rule N1)
        if cmp -s <(grep '"key"' "$D/hash-lightx2v.jsonl" | sort) <(grep '"key"' "$D/dump-lightx2v.jsonl" | sort); then
            say "this load's $n weights equal the table job's load bit for bit"
        else
            say "this load's weights differ from the table job's load"; exit 11
        fi
    fi
    # 2  arm B. It is the lowest-priority load on the host: it gives way before memory runs out for the other runs,
    # the kernel stops it first if memory runs out anyway (choom), and it starts again once memory is free: a new
    # start reads its finished forwards back.
    cd "$B" || exit 6
    told=; try=0
    grep -q '"stage": "pair", "index": 1,' "$B/progress.jsonl" 2>/dev/null && told=1
    while [ ! -e "$B/DONE" ]; do
        try=$((try + 1))
        [ "$try" -le 6 ] || { say "arm B was stopped for memory 6 times: giving up"; exit 12; }
        until_true 10800 "170 GB of free memory" mem_free || exit 5
        say "arm B starts (start $try)"
        env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN choom -n 1000 -- nice -n 19 taskset -c 56-59 "$R/venv-ref/bin/python" -I "$T/ab1135.py" r3 \
            --out "$B" --prompt-file "$PROMPT" --hyperflow-src "$R/src-gh-hyperflow/repo/src" --weights "$LX" \
            --num-frames 124 --seed "$SEED" --threads 4 --image "$START" --ours-dir "$D/ours-lightx2v" --ours-count "$n" \
            --pair "$PAIR" --name b &
        pid=$!
        gave=; peak=0; rows=$(grep -c '"stage": "pair"' "$B/progress.jsonl" 2>/dev/null)
        while kill -0 "$pid" 2>/dev/null; do
            if [ -z "$told" ]; then  # the first number the minute it exists: forward 1 has the same input in both arms
                row=$(grep '"stage": "pair", "index": 1,' "$B/progress.jsonl" 2>/dev/null | tail -n 1)
                [ -n "$row" ] && { told=1; note "t1135 LightX2V A/B, hedgehog, forward 1 (same input in both arms; ours = our loader's rounded weights, against the authors' side branch): $row; arm B's clip about 1.8 h after its start; rows in $B/progress.jsonl"; }
            fi
            seen=$(grep -c '"stage": "pair"' "$B/progress.jsonl" 2>/dev/null)
            [ "${seen:-0}" -gt "${rows:-0}" ] && { rows=$seen; result "arm B forward $seen of 4 done"; }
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
say "arm B done"
result "arm B clip written"
cd "$D" || exit 6
# the saved weights are read by arm B's start only: gone the moment its clip exists
if [ -e "$B/b.mp4" ] && [ -d /home/smarton/fasth3/data/t1135/ours-lightx2v ]; then
    gb=$(du -sxBG /home/smarton/fasth3/data/t1135/ours-lightx2v | cut -f1)
    rm -r /home/smarton/fasth3/data/t1135/ours-lightx2v \
        && note "t1135: arm B of the LightX2V A/B has its clip; deleted /home/smarton/fasth3/data/t1135/ours-lightx2v, $gb freed"
fi
# 3  the sheet
EXTRA=()  # the authors' HyperFlow run of the same cell (task 1124's), for the sharpness lines only
[ -e "$R/ref-ex4-hf/DONE" ] && [ -d "$R/ref-ex4-hf/frames" ] && EXTRA=("HyperFlow authors=$R/ref-ex4-hf/frames")
if [ -s "$OUT/SHEET-ex4lx.txt" ] && [ -s "$OUT/pair-ex4lx.mp4" ] && [ ! -d "$B/frames" ]; then
    say "the sheet is written already"  # a second start after the frames were deleted
else
    TZ=America/Los_Angeles nice -n 19 taskset -c 56-59 "$PY" -I "$T/sheet1135.py" ex4lx "$A" "$B" "$PAIR" "$OUT" "$START" "${EXTRA[@]}" \
        || { say "sheet failed"; exit 10; }
    [ -s "$OUT/SHEET-ex4lx.txt" ] && [ -s "$OUT/pair-ex4lx.mp4" ] || { say "sheet files missing"; exit 10; }
    # the lossless frames are read by the sheet only
    rm -r /home/smarton/fasth3/data/t1135/ab-ex4lx-a/frames /home/smarton/fasth3/data/t1135/ab-ex4lx-b/frames
fi
note "t1135 LightX2V A/B, hedgehog: both clips exist, sheet and numbers in $OUT (SHEET-ex4lx.txt); the look at the crops comes with the next run of the task"
result "sheet written"
say "ablx1135 ends"
