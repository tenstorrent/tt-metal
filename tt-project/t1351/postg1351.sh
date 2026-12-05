#!/bin/bash
# postg1351.sh <label>: task #1351's CPU work after each blx04 job of chain g (the chain starts it under
# harness/bin/fasth3-cpu; by hand: harness/bin/fasth3-cpu bash t1351/postg1351.sh srv). Resumable: a step whose output
# exists is skipped; only complete clips (.json, .yuv, .aud.npy) that are not warm clips are read.
# Order: the ex6 background pair first (BACKGROUND: note, once), then per ex4 clip the exports (raw st, sharpened
# st.sharp, as-served as8), perframe rows (fur window and whole frame) and the head rows, then the table (FIRST: note,
# once, when every arm is in or the plan ended), then pairs, crops and the seed-44 rows at frames 5-9.
# Env: X (result folder), O (frames folder), SEND=0 (no notes; for a test).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1351
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
LABEL=${1:-srv}
X=${X:-/home/smarton/fasth3/private/stream-flicker}; O=${O:-/home/smarton/fasth3/data/t1351/out/$LABEL}
F=/home/smarton/fasth3/data/t1351/frames; C=/home/smarton/chat-run   # C is read only
SEND=${SEND:-1}
export TZ=America/Los_Angeles
mkdir -p "$X"/clips "$X"/rows "$X"/tools/pf "$X"/log "$X"/pairs "$X"/as "$X"/background "$X"/sheets
say() { echo "postg $(date '+%H:%M:%S PST'): $*"; }
exec 9> "$X/log/postg.lock"; flock -w 3000 9 || { say "another post still runs after 50 min"; exit 0; }
say "start (label $LABEL, frames $O, result $X)"
note() {  # note <marker> <file>: one note per marker
  [ -e "$X/log/sent.$1" ] && return 0
  if [ "$SEND" = 1 ]; then
    "$T/harness/bin/ttp" note "$(cat "$2")" >> "$X/log/notes.log" 2>&1 && date > "$X/log/sent.$1" || say "note $1 not sent (see log/notes.log)"
  else say "SEND=0: note $1 not sent ($(wc -c < "$2") characters)"; fi
}
have() { [ -s "$O/$1.json" ] && [ -s "$O/$1.yuv" ] && [ -s "$O/$1.aud.npy" ]; }
ARMS="SRV=f4-eu CTL=f3r1-2e ALO=f3r1-al AHI=f3r1-ah C41=f4r1-2e D41=f4r1-al E80=f3r1-e8 F88=f3r1-f8 BIG=f3r1-bb"
text() { case $1 in SRV) echo "served: one pass 4 Euler";; CTL) echo "3 + 1 Euler (recipe)";; ALO) echo "a-lo: 3 + 1 from 0.533";;
  AHI) echo "a-hi: 3 + 1 from 0.975";; C41) echo "c-4p1: 4 + 1";; D41) echo "d-4p1-lo: 4 + 1 from 0.533";;
  E80) echo "e-s80: 3 + 1 from 0.80";; F88) echo "f-s88: 3 + 1 from 0.875";; BIG) echo "b-big: 3 + 1, small 1120x640";; esac; }
export1() {  # export1 SHORT BASE: raw and sharpened exports, checked
  [ -s "$X/clips/$1.st.mp4" ] && [ -s "$X/clips/$1.st.sharp.mp4" ] && return 0
  "$PY" -I "$T/t1328/measure1328.py" export "$X" st "$1=$2" >> "$X/log/export.log" 2>&1
  "$PY" -I "$T/t1328/measure1328.py" export "$X" st.sharp "$1=$2" >> "$X/log/export.log" 2>&1
  "$PY" -I "$T/t1328/measure1328.py" check "$X" "$X/clips/$1.st.mp4" "$X/clips/$1.st.sharp.mp4" >> "$X/log/export.log" 2>&1 || { say "check of $1 failed"; return 1; }
}
pf() {  # pf OUT CLIP [fur]: perframe.py rows of one clip
  [ -s "$1" ] && return 0
  if [ "${3:-}" = fur ]; then BOX=100,330,320,240 MARGIN=16 "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$2" > "$1.tmp" 2>> "$X/log/pf.err"
  else MARGIN=16 "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$2" > "$1.tmp" 2>> "$X/log/pf.err"; fi
  [ -s "$1.tmp" ] && mv "$1.tmp" "$1" || { say "perframe of $2 failed"; rm -f "$1.tmp"; return 1; }
}
sha256sum "$C/perframe.py" "$T/t1328/measure1328.py" "$T/t1345/measure1345.py" "$T/t1324/measure1324.py" "$T/t990/bgstab.py" "$D/measure1351.py" > "$X/tools/TOOLS.sha256" 2>/dev/null

# 1. the background pair on ex6 (served = dense, 3 + 1 Euler = arm), seeds 44 and 42
if [ ! -s "$X/background/rows.jsonl" ]; then
  ok=1; for s in 44 42; do have "srv-ex6fl-10-f4-eu-s$s" && have "srv-ex6fl-10-f3r1-2e-s$s" || ok=0; done
  if [ $ok = 1 ]; then
    : > "$X/background/pairs.txt"
    for s in 44 42; do
      export1 "X6SRV-s$s" "$O/srv-ex6fl-10-f4-eu-s$s"; export1 "X6CTL-s$s" "$O/srv-ex6fl-10-f3r1-2e-s$s"
      echo "ex6-s$s-raw $X/clips/X6SRV-s$s.st.mp4 $X/clips/X6CTL-s$s.st.mp4" >> "$X/background/pairs.txt"
      echo "ex6-s$s-sharp $X/clips/X6SRV-s$s.st.sharp.mp4 $X/clips/X6CTL-s$s.st.sharp.mp4" >> "$X/background/pairs.txt"
    done
    "$PY" "$T/t990/bgstab.py" --pairs "$X/background/pairs.txt" --out "$X/background/rows.jsonl.tmp" --viz "$X/background/img" --cell ex6-3p1 > "$X/log/bg.log" 2>&1 \
      && mv "$X/background/rows.jsonl.tmp" "$X/background/rows.jsonl" || say "bgstab failed (log/bg.log)"
    "$PY" -I "$D/measure1351.py" head "$X" "X6SRV-s44=$O/srv-ex6fl-10-f4-eu-s44" "X6SRV-s42=$O/srv-ex6fl-10-f4-eu-s42" \
      "X6CTL-s44=$O/srv-ex6fl-10-f3r1-2e-s44" "X6CTL-s42=$O/srv-ex6fl-10-f3r1-2e-s42" >> "$X/log/head.log" 2>&1
    for s in 44 42; do "$PY" -I "$T/t1328/measure1328.py" pair "$X" "ex6-s$s" "$X/clips/X6SRV-s$s.st.mp4" "$X/clips/X6CTL-s$s.st.mp4" \
      "served: one pass 4 Euler (ex6 s$s)" "3 + 1 Euler (recipe)" "$X/clips/X6CTL-s$s.wav" >> "$X/log/pair.log" 2>&1; done
  else say "ex6 pair not complete yet"; fi
fi
if [ -s "$X/background/rows.jsonl" ]; then
  jobs=$(cat "$D"/*.ran 2>/dev/null | tr '\n' ' ')
  "$PY" -I "$D/measure1351.py" bg "$X" "blx04 job(s) ${jobs:-of chain g}" > "$X/log/bgtext.log" 2>&1 && note background "$X/background/BACKGROUND.txt"
fi

# 2. ex4 clips: exports, perframe rows, head rows
for a in $ARMS; do
  short=${a%%=*}; tok=${a#*=}
  for s in 44 42 43; do
    n="$short-s$s"; base="$O/srv-ex4fl-10-$tok-s$s"
    have "srv-ex4fl-10-$tok-s$s" || continue
    [ -s "$X/rows/$n.json" ] && [ -s "$X/tools/pf/$n.as8.whole.txt" ] && continue
    export1 "$n" "$base" || continue
    pf "$X/tools/pf/$n.st.fur.txt" "$X/clips/$n.st.mp4" fur; pf "$X/tools/pf/$n.st.whole.txt" "$X/clips/$n.st.mp4"
    pf "$X/tools/pf/$n.st.sharp.fur.txt" "$X/clips/$n.st.sharp.mp4" fur; pf "$X/tools/pf/$n.st.sharp.whole.txt" "$X/clips/$n.st.sharp.mp4"
    as="$X/as/srv-ex4fl-10-$tok-s$s-as8.mp4"
    [ -s "$as" ] || "$PY" -I "$T/t1345/measure1345.py" export "$base.yuv" "$F/ex4-first.png" "$X/as" --arms as8 >> "$X/log/as.log" 2>&1
    [ -s "$as" ] && { pf "$X/tools/pf/$n.as8.fur.txt" "$as" fur; pf "$X/tools/pf/$n.as8.whole.txt" "$as"; }
    "$PY" -I "$D/measure1351.py" head "$X" "$n=$base" >> "$X/log/head.log" 2>&1 || say "head of $n failed"
    say "rows of $n in"
  done
done

# 3. the table; the FIRST note when every arm is in or the plan ended
table() { T1351_COMPLETE=$([ -e "$O/done" ] && echo 1 || echo 0) "$PY" -I "$D/measure1351.py" table "$X" > "$X/log/table.log" 2>&1; }
table; rc=$?; say "table rc $rc"
[ $rc = 0 ] && note first "$X/FIRST.txt"

# 4. pairs (served left, arm right), crops beside Console, the seed-44 rows at frames 5-9
for a in $ARMS; do
  short=${a%%=*}; [ $short = SRV ] && continue
  for s in 44 42 43; do
    [ -s "$X/clips/$short-s$s.st.mp4" ] && [ -s "$X/clips/SRV-s$s.st.mp4" ] || continue
    [ -s "$X/pairs/$short-s$s.mp4" ] || "$PY" -I "$T/t1328/measure1328.py" pair "$X" "$short-s$s" "$X/clips/SRV-s$s.st.mp4" "$X/clips/$short-s$s.st.mp4" \
      "served: one pass 4 Euler (s$s)" "$(text $short)" "$X/clips/$short-s$s.wav" >> "$X/log/pair.log" 2>&1
    if [ $short != CTL ] && [ -s "$X/clips/CTL-s$s.st.mp4" ] && [ ! -s "$X/pairs/CTL-$short-s$s.mp4" ]; then
      "$PY" -I "$T/t1328/measure1328.py" pair "$X" "CTL-$short-s$s" "$X/clips/CTL-s$s.st.mp4" "$X/clips/$short-s$s.st.mp4" \
        "3 + 1 Euler, recipe (s$s)" "$(text $short)" "$X/clips/$short-s$s.wav" >> "$X/log/pair.log" 2>&1
    fi
  done
done
st44=(); yuv44=(); lab=(); labc=()
for a in $ARMS; do
  short=${a%%=*}; tok=${a#*=}
  [ -s "$X/clips/$short-s44.st.mp4" ] || continue
  st44+=("$X/clips/$short-s44.st.mp4"); yuv44+=("$O/srv-ex4fl-10-$tok-s44.yuv"); lab+=("$short=$O/srv-ex4fl-10-$tok-s44.yuv"); labc+=("$short=$X/clips/$short-s44.st.mp4")
done
if [ ${#st44[@]} -gt 0 ]; then
  FRAMES=5,6,7,8,9 BOX=100,330,320,240 MARGIN=16 "$PY" -I "$T/t1345/measure1345.py" rows "$F/ex4-first.png" "${st44[@]}" > "$X/tools/fur59.txt.tmp" 2>> "$X/log/extra.log" && mv "$X/tools/fur59.txt.tmp" "$X/tools/fur59.txt"
  "$PY" -I "$T/t1345/measure1345.py" stale "${yuv44[@]}" > "$X/tools/stale.txt.tmp" 2>> "$X/log/extra.log" && mv "$X/tools/stale.txt.tmp" "$X/tools/stale.txt"
  CROP_FRAMES=5,6,7,8,9 BOX=100,330,320,240 "$PY" -I "$T/t1345/measure1345.py" crops "$F/ex4-first.png" "$X/sheets/fur59-s44.jpg" "${labc[@]}" >> "$X/log/extra.log" 2>&1
  "$PY" -I "$D/measure1351.py" window "$X/sheets/window-s44.jpg" "${lab[@]}" >> "$X/log/extra.log" 2>&1
fi
for s in 44 42 43; do
  cl=(); for a in $ARMS; do short=${a%%=*}; [ -s "$X/clips/$short-s$s.st.mp4" ] && cl+=("$short=$X/clips/$short-s$s.st.mp4"); done
  [ ${#cl[@]} -gt 0 ] && "$PY" -I "$T/t1328/measure1328.py" crops "$X" "$F/ex4-first.png" "$X/sheets/crops-s$s.jpg" "Console=$C/cb/b1/ttc-s$s.mp4" "${cl[@]}" >> "$X/log/extra.log" 2>&1
done
table; rc=$?; say "table rc $rc (with pairs)"
[ $rc = 0 ] && note first "$X/FIRST.txt"
date > "$X/log/done"; say "end"
