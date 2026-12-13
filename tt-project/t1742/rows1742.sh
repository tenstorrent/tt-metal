#!/bin/bash
# Task 1713, model-free end step: one low-res-first arm (l4, l3, l2, m2) against the stock clips of its own job,
# judged by tt-project/t1713/RULE.txt (lines S, B, P, V, A and the addendum of 00:25 PST 12-13 (arm H1)).
#
#   rows1742.sh <arm>            arm: l4 | l3 | l2 | m2      (run it again any time: it does only what is missing)
#
# Reads   <data>/out/c21-t1742-<arm>/ (ROWS1713K_CLIPS=<dir> names another folder): per seed 44 42 43 the stock clip
#         t1742-<arm>-ex4s-n243-f6-e-s<seed>.{mp4,json} and the arm clip ...-s<seed>-<arm>.{mp4,json}.
# Writes  <data>/arms/<arm>/ROWS-<arm>.md   the per-seed table, the lines S B P V A, then VERDICT and NOTE
#         <data>/arms/<arm>/measures.jsonl  the cache: one line a measure and clip (or pair), keyed by the clips'
#                                           frames_sha256, so a new clip under an old name is measured again
#         <data>/arms/<arm>/vb.list         the list for `fasth3-score --list` (V is never scored here: when the
#                                           logs under vb/ hold their VB lines, the next run judges V)
#         <data>/arms/<arm>/log/, bgviz/    the tools' own output, bgstab.py's masks
# S, the split of the seconds and the host load come from the records; B from t990/bgstab.py; P from the tools of
# tasks 1616 / 1700 as qual1700.sh calls them (method.py, pulse1432.py, cadence.py, perframe.py, crisp.py, dark.py,
# steps1429.py); A from audio1713k.py. All of them read the job's own mp4 exports (the lossless frames stay on the
# box); steps1429.py gets the mp4's frames decoded to a temporary yuv file. Reading and judging: rows1742.py.
# CPU only, blx04: every measure is one fasth3-cpu call on one clip or one pair, one at a time.
# Exit: 0 the table is written and nothing is missing, 1 a clip is missing or a tool failed (the table says which),
#       2 usage, 3 another run of this arm is active.
set -uo pipefail
ARM=${1:-}
case $ARM in h1) ;; *) sed -n '2,5p' "$0" >&2; exit 2 ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project
H=$P/t1742
D=/home/smarton/fasth3/data/t1742
C=${ROWS1713K_CLIPS:-$D/out/c21-t1742-$ARM}
A=$D/arms/$ARM
O=$A/measures.jsonl
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$P/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                 # the start picture the chat-run tools were always run with (qual1700.sh)
SC=/home/smarton/fasth3/private/sharp-chili
FR=/home/smarton/fasth3/data/t1444/frames     # the given pictures: ex4-first.png, ex4-last.png
TMO=${ROWS1713K_TIMEOUT:-900}                 # seconds one tool call may run (its wait for the queue is not counted)

exec 8>&-    # give an inherited fasth3-cpu lock back: each call below takes it itself
mkdir -p "$A"/{vb,tmp,log,bgviz} || exit 1
exec 9>> "$A/.run.lock"
flock -n 9 || { echo "rows1742.sh $ARM: another run of this arm is active ($A/log/run.log)"; exit 3; }
cd "$A/tmp" || exit 1
rm -rf "$A/tmp/yuv"; trap 'rm -rf "$A/tmp/yuv"' EXIT    # decoded frames a stopped run left behind (376 MB a clip)
fail=0
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S') $*" | tee -a "$A/log/run.log"; }
has() { grep -qF -- "\"k\": \"$1\"" "$O" 2>/dev/null; }
sha() { sed -n 's/.*"frames_sha256": *"\([0-9a-f]\{16\}\).*/\1/p' "$1" 2>/dev/null | head -1; }

# a tool that is not there: its line is printed "not measured" with this reason (rows1742.py reads log/why.tsv)
declare -A NOTOOL=()
: > "$A/log/why.tsv"
need() {  # need <measure> <file or command>...
    local k=$1 x; shift
    for x in "$@"; do
        case $x in /*) [ -s "$x" ] ;; *) command -v "$x" > /dev/null ;; esac && continue
        NOTOOL[$k]="tool not found: $x"; printf '%s\t%s\n' "$k" "${NOTOOL[$k]}" >> "$A/log/why.tsv"; say "NO TOOL $k: $x"; fail=1; return
    done
}
need method "$CHAT/method.py" "$PIC"
need pulse "$P/t1438/pulse1432.py"
need cadence "$CHAT/cadence.py"
need perframe "$CHAT/perframe.py" "$PIC"
need dark "$CHAT/dark.py" "$PIC"
need crisp "$SC/crisp.py" "$PIC"
need steps "$P/t1429/steps1429.py" "$FR/ex4-first.png" "$FR/ex4-last.png" ffmpeg
need bg "$P/t990/bgstab.py"
need audio "$P/t1713/audio1713k.py" ffmpeg ffprobe
[ -x "$CPU" ] && [ -x "$PY" ] && [ -s "$H/rows1742.py" ] || { say "no $CPU, $PY or $H/rows1742.py"; exit 1; }

# m <measure> <key> so|fo [VAR=value ...] <command...>: one fasth3-cpu call. so: the tool's stdout is its output;
# fo: the tool writes its output at the argument that holds @TMP@. Skipped when the cache holds the key.
# The parsed line goes to the cache (rows1742.py put). A failure logs FAILED and the run goes on.
m() {
    local k=$1 key=$2 how=$3 t=$SECONDS tmp a rc; local -a pre=() cmd=(); shift 3
    has "$key" && return 0
    [ -z "${NOTOOL[$k]:-}" ] || return 1
    case $k in method|steps) tmp=$A/tmp/$k.json ;; pulse|bg|crisp) tmp=$A/tmp/$k.jsonl ;; *) tmp=$A/tmp/$k.txt ;; esac
    while [[ ${1:-} == *=* ]]; do pre+=("$1"); shift; done
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    rm -f "$tmp"
    echo "== $(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S') $key" >> "$A/log/$k.log"
    if [ "$how" = so ]; then
        env "${pre[@]}" "$CPU" timeout "$TMO" "${cmd[@]}" > "$tmp" 2>> "$A/log/$k.log" < /dev/null 9>&-
    else
        env "${pre[@]}" "$CPU" timeout "$TMO" "${cmd[@]}" >> "$A/log/$k.log" 2>&1 < /dev/null 9>&-
    fi
    rc=$?
    if [ $rc -eq 0 ] && [ -s "$tmp" ] && "$PY" -I "$H/rows1742.py" put "$O" "$k" "$key" "$tmp" 2>> "$A/log/$k.log"; then
        say "ok $k ${key#*|} $((SECONDS - t))s"; rm -f "$tmp"; return 0
    fi
    say "FAILED $k ${key#*|} (exit $rc, $A/log/$k.log)"; fail=1; return 1
}
dec() {  # dec <clip.mp4> <out.yuv>: the mp4's frames as raw 1344x768 yuv420p, the form steps1429.py reads
    "$CPU" timeout "$TMO" ffmpeg -v error -y -threads 4 -i "$1" -an -f rawvideo -pix_fmt yuv420p "$2" >> "$A/log/steps.log" 2>&1 < /dev/null 9>&- \
        && [ -s "$2" ] && return 0
    say "FAILED decode $(basename "$1") ($A/log/steps.log)"; fail=1; rm -f "$2"; return 1
}

say "start $ARM: clips $C"
: > "$A/vb.list.tmp"
for s in 44 42 43; do
    d=t1742-$ARM-ex4s-n243-f6-e-s$s; p=$d-$ARM
    shd=; shp=
    for side in stock arm; do
        n=$d; [ $side = arm ] && n=$p
        if [ -s "$C/$n.mp4" ] && [ -s "$C/$n.json" ] && x=$(sha "$C/$n.json") && [ -n "$x" ]; then
            [ $side = stock ] && shd=$x || shp=$x
        else
            say "MISSING seed $s $side clip: $C/$n.mp4 or its record $n.json"; fail=1; continue
        fi
        c=$C/$n.mp4
        echo "$c t1742k-$ARM-s$s-$side imaging_quality,motion_smoothness $A/vb/t1742k-$ARM-s$s-$side.log" >> "$A/vb.list.tmp"
        # P lines 1, 2, 3, 4, 6 and A: one clip a call
        m method "method|$n|$x" fo "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
        echo "$n|HyperFlow Flash $side|6|$c" > "$A/tmp/pulse.list"
        m pulse "pulse|$n|$x" fo "$PY" -I "$P/t1438/pulse1432.py" read @TMP@ "$A/tmp/pulse.list"
        m cadence "cadence|$n|$x" so T1419=1 "$PY" -I "$CHAT/cadence.py" "$c"
        m perframe "perframe|$n|$x" so BOX=100,330,320,240 MARGIN=16 "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
        m dark "dark|$n|$x" so T1419=1 "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
        m audio "audio|$n|$x" so "$PY" -I "$P/t1713/audio1713k.py" "$c"
    done
    # P line 7 and the first pass: stock against itself, then the arm against stock, on the mp4s' decoded frames
    kd="steps|$d|$shd"; kp="steps|$d+$p|$shd+$shp"
    if [ -z "${NOTOOL[steps]:-}" ] && [ -n "$shd" ] && { ! has "$kd" || { [ -n "$shp" ] && ! has "$kp"; }; }; then
        y=$A/tmp/yuv; mkdir -p "$y"
        if dec "$C/$d.mp4" "$y/$d.yuv"; then
            m steps "$kd" fo "$PY" -I "$P/t1429/steps1429.py" rows @TMP@ "$y/$d.yuv" "$y/$d.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
            [ -n "$shp" ] && dec "$C/$p.mp4" "$y/$p.yuv" \
                && m steps "$kp" fo "$PY" -I "$P/t1429/steps1429.py" rows @TMP@ "$y/$d.yuv" "$y/$p.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
        fi
        rm -f "$y/$d.yuv" "$y/$p.yuv"
    fi
    # B and P line 5: one pair a call
    if [ -n "$shd" ] && [ -n "$shp" ]; then
        echo "$ARM-s$s $C/$d.mp4 $C/$p.mp4" > "$A/tmp/bg.pairs"
        m bg "bg|$d+$p|$shd+$shp" fo "$PY" -I "$P/t990/bgstab.py" --pairs "$A/tmp/bg.pairs" --out @TMP@ --viz "$A/bgviz"
        m crisp "crisp|$d+$p|$shd+$shp" fo "$PY" -I "$SC/crisp.py" "$PIC" @TMP@ "D=$C/$d.mp4" "P=$C/$p.mp4"
    fi
done
mv "$A/vb.list.tmp" "$A/vb.list"
say "measures done (fail=$fail); V list: $A/vb.list ($(wc -l < "$A/vb.list") of 6 clips)"
"$PY" -I "$H/rows1742.py" judge "$ARM" "$C" "$A" || { say "FAILED the table (rows1742.py judge)"; exit 1; }
say "end $ARM: $A/ROWS-$ARM.md, exit $fail"
exit $fail
