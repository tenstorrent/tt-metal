#!/bin/bash
# Task 1361, L0 read: bgkept.py (M1) and a strip sheet on the existing seed-44 hedgehog clips of tasks 1197/1123
# (Mystic on other bases and with the step adapters; then the full-steps clips kept beside them).
# CPU only, reads the clips in place, writes under data/t1361.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1361
CHAT=/home/smarton/chat-run
C=/home/smarton/fasth3/private/lightx2v-10eros/clips
OUT=$D/m1/stacks.tsv
group() {  # group SHEET DIR NAME...
    local sheet=$1 dir=$2 n p r; shift 2
    local ARGS=()
    for n in "$@"; do
        p=$dir/$n.mp4
        [ -s "$p" ] || { echo "missing $p"; continue; }
        ARGS+=("${n%%-ex4s*}=$p")
        grep -qF -- "$p"$'\t' "$OUT" 2>/dev/null && continue
        r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$p" </dev/null 2>> "$D/m1/stacks.err" | tail -1)
        case "$r" in "{"*) printf '%s\t%s\n' "$p" "$r" >> "$OUT" ;; *) echo "m1 failed on $n" ;; esac
    done
    "$CPU" "$PY" -I "$T/t1361/sheet.py" "$D/sheets/$sheet.jpg" "${ARGS[@]}" </dev/null \
        && printf '%s\n' "${ARGS[@]}" > "$D/sheets/$sheet.jpg.key"
    echo "L0 $sheet done rc $?"
}
group stacks-s44 "$C" s3m025-ex4s-10-f49-d-s44 s3m100-ex4s-10-f49-d-s44 s3m025hf-ex4s-10-f8-d-s44 \
    s3m025lx-ex4s-10-f4-d-s44 v1nm025hf-ex4s-10-f8-d-s44 v1nm025lx-ex4s-10-f4-d-s44 v1nhf-ex4s-10-f8-d-s44 \
    v1nlx-ex4s-10-f4-d-s44
group stacks-full-s44 "$C/beside" v1nm025-ex4s-10-f49-d-s44 v1n-ex4s-10-f49-d-s44 h3-ex4s-10-f49-d-s44 \
    s3-ex4s-10-f49-d-s44 s3hf-ex4s-10-f8-d-s44 s3lx-ex4s-10-f4-d-s44
echo "L0 all done"
