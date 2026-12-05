#!/bin/bash
# Task 1342: once pass 1 of the CPU card run is whole, its pass-1 latents beside the device twins' (p1cmp1342.py),
# written to the private folder and sent as one P1: note. Numbers only, no reading. Model-free; start it detached.
# It takes this task's fasth3-cpu place the way post1342.sh does (cpu.want, removed on every exit).
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1342
P=/home/smarton/fasth3/private/blur-cardref
REF=$D/ref/ex4-s44-f22-card
RC=$ROOT/tt-project/state/runs/4849/refchain1342.rc
if [ "${1:-}" = inner ]; then
    rm -f "$D/cpu.want"
    OMP_NUM_THREADS=1 "$ROOT/python_env/bin/python" -I "$ROOT/tt-project/t1342/p1cmp1342.py" "$REF" "$D/out" > "$P/p1-compare.txt.tmp" 2>&1
    rc=$?
    mv "$P/p1-compare.txt.tmp" "$P/p1-compare.txt"
    exit $rc
fi
end=$(( $(date +%s) + 6 * 3600 ))
while [ ! -s "$REF/p1-done.json" ] || [ ! -s "$REF/p1-latent-video.npy" ]; do
    if [ -e "$RC" ] || [ "$(date +%s)" -ge "$end" ]; then
        echo "p1cmp1342: no pass-1 latents (the chain ended or 6 h passed)"
        exit 3
    fi
    sleep 60
done
touch "$D/cpu.want"
trap 'rm -f "$D/cpu.want"' EXIT
"$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$0" inner
rc=$?
rm -f "$D/cpu.want"
echo "p1cmp1342: compare rc $rc"
[ "$rc" = 0 ] || exit "$rc"
cut -c1-400 "$P/p1-compare.txt"
"$ROOT/tt-project/harness/bin/ttp" note "P1: task #1342, numbers only, no reading yet: $(tr '\n' ';' < "$P/p1-compare.txt" | cut -c1-1100) File: $P/p1-compare.txt" || echo "p1cmp1342: the note was not sent"
exit 0
