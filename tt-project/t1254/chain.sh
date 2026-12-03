#!/bin/bash
# Task 1254: the decodes still owed and the read after each, as one fasth3-cpu call (one CPU place).
#   ttp detach chain1254 --cores 4 --mem-gb 24 --resumable -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1254/chain.sh
# Every step goes on from its saved files, so the chain is safe to start again. After each decode, every
# finished stage that has no rows file yet is read: a read that failed is tried again after the next decode.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
PRIV=/home/smarton/fasth3/private/flicker-17/vae
OUT=/home/smarton/fasth3/data/t1254
decode() {
    echo "== $(date -u +%H:%M:%S) decode $*"
    $PY tt-project/t1254/vae17.py "$@" || { echo "FAILED: decode $*"; exit 1; }
}
reads() {
    for s in S R7 L R; do
        [ -e "$OUT/$s/done" ] || continue
        [ -e "$PRIV/rows-$s.txt" ] && continue
        echo "== $(date -u +%H:%M:%S) read $s"
        if $PY tt-project/t1254/read1254.py "$s" > "$OUT/read-$s.log" 2>&1; then
            echo "read $s written: $PRIV/rows-$s.txt"
        else
            echo "FAILED: read $s (log $OUT/read-$s.log; the decodes go on, the read is tried again later)"
        fi
    done
}
for stage in ${STAGES:-S R7 L R}; do
    if [ "$stage" = L ]; then decode check L; else decode "$stage"; fi
    reads
done
echo "== $(date -u +%H:%M:%S) chain done"
