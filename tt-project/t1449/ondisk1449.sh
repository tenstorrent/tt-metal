#!/bin/bash
# The saturation rows of every clip on disk the spec names (CPU only). Usage: ondisk1449.sh OUT_DIR
set -u
OUT=$1; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; HERE=$(dirname "$0")
S=/home/smarton/fasth3/data/t1422/out; P=/home/smarton/fasth3/data/t1422/frames/ex4-first.png; B=/home/smarton/chat-run/cb/b6
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
rm -f "$OUT/ondisk.jsonl"
clips=()
for a in ttc lx hf my em em4 sem; do for s in 44 42 43; do clips+=("$B/$a-s$s.mp4"); done; done
for a in f4-eu f3r1-2e f5-eu f8-eu f8-lc f12-lc; do for s in 44 42 43; do clips+=("$S/srv/srv-ex4fl-10-$a-s$s.yuv"); done; done
for s in 44 42 43; do clips+=("$S/srv/srv-ex4s-4-f8r3-2p-s$s.yuv" "$S/bs/bs-ex4s-10-f8-2p-s$s.yuv" "$S/v1n/v1n-ex4fl-10-f49-eu-s$s.yuv"); done
SAT_JSONL="$OUT/ondisk.jsonl" $CPU $PY -I "$HERE/sat1449.py" "$P" "${clips[@]}" > "$OUT/ondisk.txt" 2> "$OUT/ondisk.err"
echo "done rc=$?" >> "$OUT/ondisk.err"
