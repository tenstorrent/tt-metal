#!/bin/bash
# after1526.sh (no arguments): task 1526's CPU reads once the chain (chain1526.sh) has ended, on blx04. Nothing here
# touches the device, and nothing is scored on blx04.
# Gate: it exits 0 at once, with one line that says what it found, when the chain's done marker t1526/chain1526.done
# is not there or /home/smarton/fasth3/data/t1526/GAIN.txt has no line `GAIN PASS`.
# Then, one after the other (each CPU batch through harness/bin/fasth3-cpu, one process at a time):
#   1 qual1526.sh for (flashon-mo, flashoff-mo), (flashon-sc1, flashoff-sc1), (flashld-mo, flashoff-mo),
#     (flashld-sc1, flashoff-sc1); a pair with a label that holds no timed clip is skipped
#                                         -> <root>/post/QUAL-<ARM>-vs-<BASE>.txt, <root>/post/<ARM>-vs-<BASE>/
#   2 audio1526.py over the six labels    -> <root>/post/AUDIO.txt
#   3 the 18 timed clips as mp4 (the pairs' raw exports, linked; one a pair did not make is exported here)
#                                         -> <root>/post/vb/clips/, the list <root>/post/vb1526.list
#   4 harness/bin/fasth3-score --list <root>/post/vb1526.list (no route option: it picks the route, and blocks until
#     the scores are in; exit 75 = no route now, nothing scored: the line it printed goes into AFTER.txt and this
#     goes on)                            -> <root>/post/vb/<clip>.log, read into <root>/post/VB.txt
#   5 <root>/post/AFTER.txt: what each step did, every output file, last line `AFTER1526 DONE`
# <root> = /home/smarton/fasth3/data/t1526 (T1526_ROOT replaces it, for tests). A rerun skips what is there (a clip's
# log with a `VB ` line is not scored again); AUDIO.txt, VB.txt, the list and AFTER.txt are written again.
# For tests: AFTER1526_DONE=<file> stands for the done marker, AFTER1526_SCORE=<command> for fasth3-score.
# Exit 0, or 1 when a step failed (AFTER.txt is written either way). It waits on the scoring host:
#   ttp detach --cores 4 after1526 --idle-ok "waits on the scoring host" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1526/after1526.sh
set -u
D=$(cd "$(dirname "$0")" && pwd)
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
M5=$T/t1345/measure1345.py
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png: the picture argument of the raw export (not used by --arms raw)
ROOT=${T1526_ROOT:-/home/smarton/fasth3/data/t1526}
DONE=${AFTER1526_DONE:-$D/chain1526.done}
SCORE=${AFTER1526_SCORE:-$T/harness/bin/fasth3-score}
P=$ROOT/post
LABELS="flashoff-mo flashon-mo flashld-mo flashoff-sc1 flashon-sc1 flashld-sc1"
DIMS=subject_consistency,background_consistency,imaging_quality

[ -e "$DONE" ] || { echo "after1526: nothing done: no done marker $DONE (the chain has not ended)"; exit 0; }
MARK=$(tr '\n' ' ' < "$DONE" | cut -c1-120)
if ! grep -qx 'GAIN PASS' "$ROOT/GAIN.txt" 2>/dev/null; then
    if [ -e "$ROOT/GAIN.txt" ]; then found="its last line: $(tail -n 1 "$ROOT/GAIN.txt" | cut -c1-200)"; else found="no such file"; fi
    echo "after1526: nothing done: no line 'GAIN PASS' in $ROOT/GAIN.txt ($found); done marker $DONE: $MARK"
    exit 0
fi

exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$P"/{log,tmp/exp,vb/clips} || exit 3
fail=0; STEPS=()
log() { echo "$(TZ=America/Los_Angeles date '+%F %T') $*" | tee -a "$P/log/after.log"; }
step() { STEPS+=("$*"); log "$*"; }
has() { compgen -G "$ROOT/out/$1/$1-mos-*.json" > /dev/null || compgen -G "$ROOT/out/$1/$1-sc1s-*.json" > /dev/null; }
log "after1526 start: root $ROOT; done marker: $MARK"

# AFTER1526_VB_ONLY=1: steps 1 and 2 are left as they are on disk (a rerun only for the scores)
if [ -n "${AFTER1526_VB_ONLY:-}" ]; then step "steps 1 and 2 (picture and audio rows): kept as on disk, AFTER1526_VB_ONLY is set"; else
    # 1 the picture rows, pair by pair
    for pair in "flashon-mo flashoff-mo" "flashon-sc1 flashoff-sc1" "flashld-mo flashoff-mo" "flashld-sc1 flashoff-sc1"; do
        read -r a b <<< "$pair"
        none=; for l in $a $b; do has "$l" || none="$none $l"; done
        if [ -n "$none" ]; then step "qual1526.sh $a $b: skipped, no timed clip under $ROOT/out of:$none"; continue; fi
        log "qual1526.sh $a $b starts (its lines: $P/log/qual-$a-vs-$b.out)"
        bash "$D/qual1526.sh" "$a" "$b" >> "$P/log/qual-$a-vs-$b.out" 2>&1 </dev/null; rc=$?
        [ $rc = 0 ] || fail=1
        step "qual1526.sh $a $b: exit $rc; table $P/QUAL-$a-vs-$b.txt$([ -s "$P/QUAL-$a-vs-$b.txt" ] || echo ' (NOT written)')"
    done

    # 2 the audio rows
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$D/audio1526.py" "$ROOT" $LABELS > "$P/tmp/AUDIO.txt" 2>> "$P/log/audio.err" </dev/null; rc=$?
    case $rc in
        0) mv "$P/tmp/AUDIO.txt" "$P/AUDIO.txt"; step "audio1526.py: exit 0; $P/AUDIO.txt" ;;
        1) mv "$P/tmp/AUDIO.txt" "$P/AUDIO.txt"; step "audio1526.py: exit 1, no clip with audio read; $P/AUDIO.txt" ;;
        *) fail=1; step "audio1526.py: FAILED, exit $rc ($P/log/audio.err); AUDIO.txt not written by this run" ;;
    esac
fi

# 3 the VBench clips and the list: <clip.mp4> <tag> <dims> <log file>
L=$P/vb1526.list; : > "$P/tmp/vb.list"; missing=
for l in $LABELS; do
    case $l in *-sc1) req=sc1s; seeds="43 44 45" ;; *) req=mos; seeds="44 42 43" ;; esac
    for s in $seeds; do
        n=$l-$req-n362-f6-t-s$s; c=$P/vb/clips/$n-raw.mp4; y=$ROOT/out/$l/frames/$n.yuv
        if [ ! -s "$c" ]; then
            for x in "$P"/*-vs-*/clips/"$n-raw.mp4"; do
                [ -s "$x" ] && { ln "$x" "$c" 2>/dev/null || cp "$x" "$c"; } && break
            done
        fi
        if [ ! -s "$c" ] && [ -s "$ROOT/out/$l/$n.json" ] && [ -s "$y" ]; then
            t=$SECONDS
            if "$CPU" "$PY" -I "$M5" export "$y" "$FR/ex4-first.png" "$P/tmp/exp" --arms raw >> "$P/log/export.log" 2>&1 </dev/null \
                && [ -s "$P/tmp/exp/$n-raw.mp4" ] && mv "$P/tmp/exp/$n-raw.mp4" "$c"; then log "ok export $n $((SECONDS - t))s"
            else rm -f "$P/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; fi
        fi
        if [ -s "$c" ]; then echo "$c vb1526-$n $DIMS $P/vb/$n.log" >> "$P/tmp/vb.list"; else missing="$missing $n"; fi
    done
done
mv "$P/tmp/vb.list" "$L"
rows=$(grep -c . "$L" || true)
step "VBench list: $rows of 18 clips in $L${missing:+; no clip (not rendered, or its export failed):$missing}"

# 4 the scores: fasth3-score picks the route; nothing is scored on blx04
if [ "$rows" -gt 0 ]; then
    log "$SCORE --list $L starts (it blocks until the scores are in)"
    "$SCORE" --list "$L" > "$P/tmp/score.out" 2>&1 </dev/null; rc=$?
    { echo "== $(TZ=America/Los_Angeles date '+%F %T') exit $rc"; cat "$P/tmp/score.out"; } >> "$P/log/score.out"
    line=$(grep -a '^{"route"' "$P/tmp/score.out" | tail -n 1)
    [ -n "$line" ] || line=$(tail -n 1 "$P/tmp/score.out" | cut -c1-300)
    case $rc in
        0) step "fasth3-score --list: exit 0${line:+: $line}" ;;
        75) step "fasth3-score --list: exit 75, no scoring route took the rows on this call (run it again later): $line" ;;
        *) fail=1; step "fasth3-score --list: FAILED, exit $rc: $line ($P/log/score.out)" ;;
    esac
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I - "$L" "$DIMS" $LABELS > "$P/tmp/VB.txt" 2>> "$P/log/vb.err" <<'EOF' && mv "$P/tmp/VB.txt" "$P/VB.txt" || { log "FAILED VB.txt"; fail=1; }
import json
import sys
from pathlib import Path

lst, dims, labels = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
rows = {}
for line in Path(lst).read_text().splitlines():
    p = line.split()
    if len(p) < 4:
        continue
    v = None
    try:
        for x in Path(p[3]).read_text(errors="replace").splitlines():
            if x.startswith("VB "):
                v = json.loads(x[3:])
    except (OSError, ValueError):
        pass
    rows[Path(p[3]).name[: -len(".log")]] = v if isinstance(v, dict) and all(isinstance(v.get(d), (int, float)) for d in dims) else None
print(f"VBENCH (task 1526): fasth3-score's logs of the list {lst}; {sum(v is not None for v in rows.values())} of {len(rows)} listed clips scored.")
print("Rule (RULE-port-add-1526.txt): on each scene the ON three-seed mean of each dimension not below OFF's. A mean is given only with all 3 clips scored.")
means = {}
for label in labels:
    mine = {n: v for n, v in rows.items() if n.startswith(label + "-")}
    for n, v in mine.items():
        print(f"{n:<40} " + ("  ".join(f"{d} {v[d]:.4f}" for d in dims) if v else "not scored"))
    got = [v for v in mine.values() if v]
    if len(got) == 3 and len(mine) == 3:
        means[label] = {d: sum(v[d] for v in got) / 3 for d in dims}
for label in labels:
    n = sum(1 for k, v in rows.items() if k.startswith(label + "-") and v)
    print(f"MEAN {label}: " + ("  ".join(f"{d} {means[label][d]:.4f}" for d in dims) if label in means else f"n/a ({n} of 3 clips scored)"))
for label in labels:
    kind, _, scene = label.partition("-")
    base = f"flashoff-{scene}"
    if kind == "flashoff" or label not in means or base not in means:
        continue
    parts = [f"{d} {means[label][d] - means[base][d]:+.4f} (not below: {'HOLD' if means[label][d] >= means[base][d] else 'MISS'})" for d in dims]
    print(f"AGAINST {base}, {label}{' (the spread arm: decides nothing)' if kind == 'flashld' else ''}: " + "; ".join(parts))
EOF
    step "VBench rows: $P/VB.txt: $(head -n 1 "$P/VB.txt" 2>/dev/null | sed 's/.*; //')"
else
    step "fasth3-score: not called, the list has no line"
fi

# 5 what was written
{
    echo "AFTER1526 (task 1526): the CPU reads after the chain. Written $(TZ=America/Los_Angeles date '+%F %H:%M PST') by tt-project/t1526/after1526.sh. Root $ROOT."
    echo "gate: done marker $DONE: $MARK; $ROOT/GAIN.txt has the line GAIN PASS"
    printf '%s\n' "${STEPS[@]}"
    echo "Output files (every file under $P but its tmp folders; the links to the jobs' frames in the fr/ folders are not listed):"
    echo "$P/AFTER.txt"
    find "$P" -mindepth 1 -type d -name tmp -prune -o -type f -not -path "$P/AFTER.txt" -print | LC_ALL=C sort
    echo "AFTER1526 DONE"
} > "$P/tmp/AFTER.txt"
mv "$P/tmp/AFTER.txt" "$P/AFTER.txt"
log "after1526 done: fail=$fail; $P/AFTER.txt"
exit $fail
