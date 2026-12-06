#!/bin/bash
# finish1400.sh  (task 1400)   the ending of the task once scene 2's VBench scores are in; run as the wait's
# on_pass_cmd (model-free, from the project root) or by a run. Safe to run twice: each post has its marker file.
#
# It ends the task only on the path its texts were written for: all six scores of scene 2 in, line (a) holding on
# both scenes, every other line as it read at 04:00 PST 12-06 (scene 1 holds all, scene 2 misses line (e) only).
# Then, as the spec's update of 03:20 PST orders: the note `ROWS motion2-vbench s2`, one reply to sulphur, the note
# `ROWS sulphur-note motion2`, the receipt of obligation o497 and the done hand-off in $TTP_RESULT.
# Every other path prints why and exits 1, which wakes a run: a score lacking (rerun the list), line (a) missing
# (rows with that seed's pair path and a look, no note to sulphur; the coordinator decides).
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=${T1400_TTP:-$ROOT/tt-project/harness/bin/ttp}
PY=$ROOT/python_env/bin/python
D=$ROOT/tt-project/t1400
R=${T1400_R:-/home/smarton/fasth3/private/blur-textonly/motion2}
F=$R/final
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }

[ -n "${TTP_RESULT:-}" ] || { echo "finish1400: TTP_RESULT is not set"; exit 1; }
if [ ! -s "$R/vb-s2.done" ]; then
    echo "finish1400: $R/vb-s2.done is not there: scene 2's scoring step (after1400.sh s2) has not ended; scores in: $(grep -a -l '^VB ' "$R"/vb/s2-*.log 2>/dev/null | wc -l) of 6"
    exit 1
fi
n=$(grep -a -l '^VB ' "$R"/vb/s2-*.log 2>/dev/null | wc -l)
if [ "$n" != 6 ]; then
    echo "finish1400: scene 2 has $n of 6 scores ($(cat "$R/vb-s2.done")); lacking:"
    for f in "$R"/vb/s2-*.log; do grep -a -q '^VB ' "$f" || echo "  $(basename "$f" .log)"; done
    echo "rerun the list of the arm lacking, detached: tt-project/harness/bin/fasth3-score --exabox --list $R/vb/list-s2-<arm>.txt"
    exit 1
fi

# the table of scene 2 is rebuilt by after1400.sh before the marker; rebuild it here when it still lacks the scores
if grep -q 'null' "$R/table-s2.json" 2>/dev/null && grep -q '"M1"' "$R/table-s2.json"; then
    if "$PY" -I -B - "$R/table-s2.json" <<'EOF'
import json, sys
t = json.load(open(sys.argv[1]))
sys.exit(0 if any(v is None for a in ("tree", "text") for v in t["M1"][a]) else 1)
EOF
    then
        "$PY" -I -B "$D/measure1400.py" table s2 > "$R/ROWS-s2.txt.tmp" 2>> "$R/log/table.err" && mv "$R/ROWS-s2.txt.tmp" "$R/ROWS-s2.txt" \
            || { echo "finish1400: the table of scene 2 could not be rebuilt: $(tail -c 300 "$R/log/table.err")"; exit 1; }
    fi
fi

mkdir -p "$F"
"$PY" -I -B "$D/finish1400.py" compose "$R" "$F" > "$F/compose.out" 2>&1
rc=$?
cat "$F/compose.out"
if [ $rc != 0 ]; then
    echo "finish1400: the texts were not written (composer exit $rc: 3 = line (a) misses, 4 = something else); nothing was posted"
    exit 1
fi
for f in vbench-s2.txt sulphur.txt sulphur-rows.txt receipt.txt result.json; do
    [ -s "$F/$f" ] || { echo "finish1400: $F/$f is empty"; exit 1; }
done

post() {  # post <marker> <what> <ttp args...>: once, guarded by the marker
    local mark=$1 what=$2
    shift 2
    if [ -e "$mark" ]; then echo "$what: already posted ($(cat "$mark"))"; return 0; fi
    if "$TTP" "$@" > "$mark.out" 2>&1; then
        now > "$mark"
        echo "$what: posted"
    else
        echo "finish1400: $what failed: $(tail -c 300 "$mark.out")"
        exit 1
    fi
}
post "$R/vbench-s2.posted" "note ROWS motion2-vbench s2" note "$(cat "$F/vbench-s2.txt")"
post "$R/sulphur-note.sent" "reply to sulphur" note --reply 225e7f3275c94fe1 "$(cat "$F/sulphur.txt")"
post "$R/sulphur-rows.posted" "note ROWS sulphur-note motion2" note "$(cat "$F/sulphur-rows.txt")"

if [ ! -e "$R/receipt-o497.posted" ]; then
    ev=$(cat "$F/receipt.txt")
    if "$TTP" obligation receipt --task 1400 o497 "$ev" > "$R/receipt-o497.out" 2>&1 \
        || "$TTP" obligation receipt o497 "$ev" >> "$R/receipt-o497.out" 2>&1; then
        now > "$R/receipt-o497.posted"
        echo "o497 receipt filed"
    else
        echo "finish1400: the o497 receipt failed: $(tail -c 300 "$R/receipt-o497.out")"
        exit 1
    fi
fi

cp "$F/result.json" "$TTP_RESULT.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" && echo "done hand-off written to $TTP_RESULT"
