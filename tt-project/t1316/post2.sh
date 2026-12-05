#!/bin/bash
# post2.sh: after the srv post step, the sol clips' post step, the Console and chat clips' rows, the crops sheets,
# VBench of the sol clips, then the table and the page (run detached; task 1316).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1316
R=/home/smarton/fasth3/private/stream-cuts
F=/home/smarton/fasth3/data/t1316/frames
C=/home/smarton/chat-run/cb/b1
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
RUN=$1
export TZ=America/Los_Angeles
n=0
until [ -f "$RUN/post1316srv.rc" ]; do n=$((n + 1)); [ $n -gt 360 ] && { echo "post2: the srv post step did not end in 60 min"; exit 8; }; sleep 10; done
echo "post2: srv post rc $(cat "$RUN/post1316srv.rc") at $(date '+%H:%M:%S PST')"
bash "$D/post1316.sh" sol || { echo "post2: sol post step failed rc $?"; exit 9; }
echo "post2: sol post done at $(date '+%H:%M:%S PST')"
# VBench of the sol clips beside the rest (its own places; more than 4 clips go to exabox)
mkdir -p "$R/vb"
: > "$R/vb/list-sol.txt.tmp"
for c in "$R"/clips/sol-ex4fl-10-*.mp4; do
    case $c in *.sharp.mp4) continue ;; esac
    b=$(basename "$c" .mp4)
    echo "$c $b subject_consistency,background_consistency,imaging_quality $R/vb/$b.log" >> "$R/vb/list-sol.txt.tmp"
done
mv "$R/vb/list-sol.txt.tmp" "$R/vb/list-sol.txt"
"$T/harness/bin/fasth3-score" --list "$R/vb/list-sol.txt" > "$R/log/vb-sol.log" 2>&1 &
vb=$!
chat=()
for k in ttc sem soe em4; do for s in 44 42 43; do [ -f "$C/$k-s$s.mp4" ] && chat+=("$C/$k-s$s.mp4"); done; done
"$CPU" "$PY" -I /home/smarton/chat-run/perframe.py /home/smarton/chat-run/chili/ex4-first.jpg "${chat[@]}" \
    > "$R/log/perframe-console.txt.tmp" 2> "$R/log/perframe-console.err" && mv "$R/log/perframe-console.txt.tmp" "$R/perframe-console.txt"
echo "post2: perframe console rc $?"
more=()
for k in sem soe; do for s in 44 42 43; do [ -f "$C/$k-s$s.mp4" ] && more+=("$C/$k-s$s.mp4"); done; done
[ ${#more[@]} -gt 0 ] && { "$CPU" "$PY" -I "$D/measure1316.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${more[@]}"; echo "post2: chat rows rc $?"; }
for s in 44 42; do
    a=()
    for pair in "served=srv-ex4fl-10-f4-eu" "2p4+1=srv-ex4fl-10-f4r1-2p" "2p3+1=srv-ex4fl-10-f3r1-2p" "2p4+2=srv-ex4fl-10-f4r2-2p" "1p3=srv-ex4fl-10-f3-eu" \
        "ov32=sol-ex4fl-10-f4-d" "ddds=sol-ex4fl-10-f4-s3" "ddss=sol-ex4fl-10-f4-s2" "dsss=sol-ex4fl-10-f4-s1" "ov32+2p4+1=sol-ex4fl-10-f4r1-2p" "ov32+2p3+1=sol-ex4fl-10-f3r1-2p"; do
        f=$R/clips/${pair#*=}-s$s.mp4
        [ -f "$f" ] && a+=("${pair%%=*}=$f")
    done
    [ -f "$C/ttc-s$s.mp4" ] && a+=("console=$C/ttc-s$s.mp4")
    "$CPU" "$PY" -I "$D/measure1316.py" crops "$R" "$F/ex4-first.png" "$R/crops-s$s.jpg" "${a[@]}"; echo "post2: crops s$s rc $?"
done
table() {
    "$PY" -I "$D/table1316.py" "$R" /home/smarton/fasth3/data/t1316/out "$R/index.html" > "$R/TABLE-CUTS.txt.tmp" 2> "$R/log/table.err" \
        && mv "$R/TABLE-CUTS.txt.tmp" "$R/TABLE-CUTS.txt"
    echo "post2: table rc $? at $(date '+%H:%M:%S PST')"
}
table
touch "$R/log/table1.done"
# the srv list (started by the session) and the sol list: wait for both, at most 40 min, then the table again
n=0
while kill -0 $vb 2>/dev/null || [ ! -f "$RUN/vb1316srv.rc" ]; do n=$((n + 1)); [ $n -gt 240 ] && { echo "post2: VBench not done in 40 min, table without the missing rows"; break; }; sleep 10; done
table
echo "post2: done"
