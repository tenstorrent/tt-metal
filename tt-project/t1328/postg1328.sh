#!/bin/bash
# Task 1328 cell regrid-4 (rule line D6): CPU rows of the re-gridded one-pass stream clip, after the device chain g.
# chain1328.sh starts this under fasth3-cpu after each job (so no fasth3-cpu inside); by hand:
#   harness/bin/fasth3-cpu bash t1328/postg1328.sh srv
# It does nothing until all nine timed clips exist, so no CPU step of ours runs beside our own timed renders.
# Lossless frames stay in /home/smarton/fasth3/data/t1328/out/srv until 2026-12-12 (ledger #7390). Reruns resume.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1328
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R=/home/smarton/fasth3/private/stream-2pass; O=/home/smarton/fasth3/data/t1328/out/srv
F=/home/smarton/fasth3/data/t1328/frames; C=/home/smarton/chat-run   # C is read only
export TZ=America/Los_Angeles
say() { echo "postg $(date '+%H:%M:%S PST'): $*"; }
[ -e "$R/log/done.regrid" ] && { say "done before"; exit 0; }
[ -s "$F/ex4-first.png" ] || F=/home/smarton/fasth3/data/t1316/frames
ITEMS=(); CL=(); CS=()
for s in 44 42 43; do for a in eu:SRVg ga:GA gb:GB; do
    b=$O/srv-ex4fl-10-f4-${a%%:*}-s$s; lab=${a##*:}
    { [ -s "$b.json" ] && [ -s "$b.yuv" ] && [ -s "$b.aud.npy" ]; } || { say "waits: $(basename $b) is not rendered yet"; exit 0; }
    ITEMS+=("$lab-s$s=$b"); CL+=("$R/clips/$lab-s$s.st.mp4"); CS+=("$R/clips/$lab-s$s.st.sharp.mp4")
done; done
exec 9> "$R/log/postg.lock"; flock -n 9 || { say "another post runs"; exit 0; }
fail() { say "FAILED: $*"; date > "$R/log/failed.regrid"; exit 1; }
rm -f "$R/log/failed.regrid"
say "export"
"$PY" -I "$D/measure1328.py" export "$R" st "${ITEMS[@]}" || fail "export st"
"$PY" -I "$D/measure1328.py" export "$R" st.sharp "${ITEMS[@]}" || fail "export st.sharp"
"$PY" -I "$D/measure1328.py" check "$R" "${CL[@]}" "${CS[@]}" || fail "check"
sha256sum "$C/perframe.py" > "$R/tools/TOOLS-REGRID.sha256"
say "fur window"
for m in st st.sharp; do
    if [ $m = st ]; then clips=("${CL[@]}"); else clips=("${CS[@]}"); fi
    o=$R/tools/perframe.fur.regrid.$m.txt
    [ -s "$o" ] && continue
    BOX=100,330,320,240 MARGIN=16 "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "${clips[@]}" > "$o.tmp" \
        2> "$R/log/perframe.fur.regrid.$m.err" || fail "perframe $m"
    mv "$o.tmp" "$o"
done
say "rows of RULE-CUTS"
"$PY" -I "$D/measure1328.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${CL[@]}" || fail "rows"
say "table"
"$PY" -I "$D/regrid1328.py" "$R" "$O" > "$R/log/regrid.log" 2>&1 || fail "regrid table (log/regrid.log)"
date > "$R/log/done.regrid"
say "all done: $R/TABLE-REGRID.txt"
