#!/usr/bin/env bash
# Task 1469 (video shift 12): the watcher on blx04 of the float32 CPU reference render on a Beanfield box (read-only there, except the
# LEAVE file that asks the render to leave at the next saved forward, and two sha256 lists beside its outputs).
#   watch1469.sh ALIAS clip    until the finished clip and its held row exist: RATE note after forward 1, first-pass
#                              note from the box's own row, ref.yuv fetched, post1469.sh run, exit 0
#   watch1469.sh ALIAS all     until DONE (x0 after each forward decoded): per-forward note from the box's rows,
#                              everything fetched (forward files last), post1469.sh run again, exit 0
# Exit 1: the render died (its log tail is in a note) or a fetch failed 4 times. Exit 2: it left on request.
# To ask the render to leave: touch /home/smarton/fasth3/data/t1469/LEAVE-REQUEST on blx04.
set -uo pipefail
A=${1:?alias}; PHASE=${2:-clip}
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; E=$R/tt-project/t1469; E1438=$R/tt-project/t1438
D=/home/smarton/fasth3/data/t1469; T=/mnt/raid/smarton/fasth3-t1469; RO=$T/ref-s44; JOB=${JOB:-bean1469}
F=$D/ref-fetch; LOG=$D/watch-$A.log; ST=$D/watch-$A.state; PO=/home/smarton/fasth3/private/pulse/held-ref-shift12
TWINROW=/home/smarton/fasth3/private/pulse/held-by-request.jsonl; TWINNAME=lx-e-n175-s44
DEC=${DEC:-25}  # minutes a decode is taken to last at 175 frames (23 to 25 min in task 1438's run)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$F" "$PO"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst_at() { TZ=America/Los_Angeles date -d "@$1" +"%H:%M PST %m-%d"; }
rsh() { timeout 90 $SSH "$A" "$1" < /dev/null; }
# a whole token: "done=" also sits inside "rdone=1", which ended phase all at RENDER-DONE on 12-07 15:27 PST
field() { echo "$1" | grep -m1 '^sig:' | tr ' ' '\n' | grep -m1 "^$2=" | cut -d= -f2; }
note() { "$TTP" note "$1" > /dev/null 2>&1; say "note: $1"; }
rate=0; seen=0; left=0; firstpass=0; perfwd=0; dead=0; lastbl=; lastrec=$(date +%s)
[ -f "$ST" ] && . "$ST"
keep() { printf 'rate=%s; seen=%s; left=%s; firstpass=%s; perfwd=%s\n' $rate $seen $left $firstpass $perfwd > "$ST.tmp" && mv "$ST.tmp" "$ST"; }
fetch() {  # rsync arguments; 4 tries
  local i
  for i in 1 2 3 4; do
    timeout 3000 rsync -a -z --partial -e "$SSH" "$@" < /dev/null && return 0
    say "fetch try $i failed: $*"; sleep 60
  done
  note "task 1469 watcher: a fetch from $A failed 4 times ($*); the files stay on the box, the watcher stops (exit 1)"
  exit 1
}
boxrows() {  # the box's own rows beside the twin's row of the table of task 1432 -> $1 (text), first-pass line on stdout
  grep -h '^{' "$F/held-box.jsonl" > "$D/box-rows.jsonl" 2> /dev/null
  grep -h "\"name\": \"$TWINNAME\"" "$TWINROW" | tail -n 1 | sed "s/\"name\": \"$TWINNAME\"/\"name\": \"twin\"/" >> "$D/box-rows.jsonl"
  /usr/bin/python3 -I "$E1438/rows1438.py" "$D/box-rows.jsonl" "$1" 2>&1 | head -c 500
}

# the read ends with `true`: without it the ssh returned 1 whenever no LEAVE file existed, and the watcher read the
# box only after a leave (12-08: nothing read through forward 2 until run 5706 found it)
say "watcher start: $A, phase $PHASE, state rate=$rate seen=$seen left=$left firstpass=$firstpass perfwd=$perfwd"
while :; do
  st=$(rsh "bash $T/bin/status1469.sh; echo \"job: \$(head -1 $T/detach/$JOB.rc 2> /dev/null | cut -c1-20)\"; p=\$(head -1 $RO/pid 2> /dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ] && echo alive: 1 || echo alive: 0; [ -e $T/LEAVE ] && echo \"leave: \$(head -c 150 $T/LEAVE | tr '\\n' ' ')\"; true") || { sleep 240; continue; }
  echo "$st" > "$D/watch-$A.last"
  n=$(field "$st" fwd); n=${n:-0}
  while [ "$seen" -lt "$n" ]; do
    seen=$((seen + 1))
    m=$(echo "$st" | grep '^fwd:' | grep -o "forward $seen: [0-9.]* min" | grep -o '[0-9.]* min' | cut -d' ' -f1)
    say "forward $seen of 4 kept (${m:-read back} min)"
    "$TTP" progress report result --key "bean1469-f$seen" "forward $seen of 4 kept on $A (${m:-?} min)" > /dev/null 2>&1
    "$TTP" obligation progress o569 "task 1469: forward $seen of 4 of the float32 CPU reference at video shift 12 (LightX2V first+last, seed 44, 175 frames) is saved on $A: $RO/forward0$((seen - 1)).pt, ${m:-?} min" --task 1469 > /dev/null 2>&1
    keep; lastrec=$(date +%s)
  done
  # a forward can outlast the 2 h between records that obligation o569 asks for (other tasks' scoring shares the box's
  # cores): one record per 100 min from the block line, only when the block moved on
  bl=$(echo "$st" | grep -m 1 '^blk:' | grep -o '"forward": [0-9]*, "block": [0-9]*' | tr -dc '0-9,')
  if [ -n "$bl" ] && [ "$bl" != "$lastbl" ] && [ $(($(date +%s) - lastrec)) -ge 6000 ]; then
    "$TTP" obligation progress o569 "task 1469: the float32 CPU reference at video shift 12 on $A is in forward ${bl%,*} of 4 at block ${bl#*,} of 50 ($n forwards saved in $RO)" --task 1469 > /dev/null 2>&1
    say "progress record: forward ${bl%,*} block ${bl#*,}"
    lastbl=$bl; lastrec=$(date +%s)
  fi
  if [ "$rate" = 0 ] && [ "$n" -ge 1 ]; then
    m=$(echo "$st" | grep '^fwd:' | grep -o 'forward [0-9]*: [0-9.]* min' | head -1 | grep -o '[0-9.]* min' | cut -d' ' -f1)
    if [ -n "$m" ]; then
      clip=$(awk -v m="$m" -v l=$((4 - n)) -v d="$DEC" -v now="$(date +%s)" 'BEGIN { printf "%d", now + (m * l + d) * 60 }')
      end=$(awk -v c="$clip" -v d="$DEC" 'BEGIN { printf "%d", c + 3 * d * 60 }')
      note "RATE: float32 CPU reference at video shift 12 of task 1469 on $A ($(sed -n 's/^facts=//p' "$D/go.state" 2> /dev/null | tail -n 1 | grep -o 'cpu=[^ ;]*' | tr '_' ' '), 28 threads, authors' Diffusers pipeline): forward 1 took $m min ($(awk -v m="$m" 'BEGIN { printf "%d", m * 60 }') s a forward). Estimates, not promises: the clip and its held row about $(pst_at $clip), the decodes after each forward about $(pst_at $end) (a decode is taken as $DEC min, as in task 1438's shift 6 run). Same request as that run: LightX2V 4 forwards, first+last pictures (hedgehog ex4), seed 44, 175 frames (7.3 s), 1344x768, the device twin's start noise; only the video shift differs (12 against 6)."
      rate=1; keep
    fi
  fi
  if [ "$left" = 0 ]; then
    why=""
    [ -e "$D/LEAVE-REQUEST" ] && why="asked on blx04: $(head -c 200 "$D/LEAVE-REQUEST" | tr '\n' ' ')"
    if [ -n "$why" ] && rsh "echo '$(date -u +%FT%TZ) leave asked' > $T/LEAVE"; then
      left=1; keep
      note "task 1469: the reference render on $A was asked to leave at its next saved forward ($why); its forwards so far stay in $RO"
    fi
  fi
  job=$(echo "$st" | grep '^job: ' | cut -d' ' -f2)
  lv=$(echo "$st" | sed -n 's/^leave: //p' | head -n 1)
  if [ "$job" = 75 ] || { [ -n "$job" ] && [ "$job" != 0 ] && [ "$(field "$st" done)" != 1 ] && { [ -n "$lv" ] || [ -e "$D/STOPPED" ]; }; }; then
    note "task 1469: the reference render at video shift 12 left $A (job rc $job; ${lv:-$(head -c 150 "$D/STOPPED" 2> /dev/null)}) with $n of 4 forwards saved in $RO; a launch of go1469.sh with RESUME=1 checks the box again and goes on from them"
    exit 2
  fi
  isdone=$(field "$st" done); rdone=$(field "$st" rdone)
  refrow=$(echo "$st" | grep -c '^held: {"name": "ref"')
  if [ "$PHASE" = clip ] && [ "$rdone" = 1 ] && echo "$st" | grep -q '^yuv: [0-9a-f]\{64\} ' && { [ "$refrow" -ge 1 ] || [ "$isdone" = 1 ]; }; then break; fi
  [ "$isdone" = 1 ] && break
  if [ -n "$job" ] && [ "$(echo "$st" | grep -c '^alive: 0')" = 1 ]; then
    dead=$((dead + 1))
    if [ $dead -ge 2 ]; then
      tail=$(rsh "tail -n 20 $T/detach/$JOB.log | cut -c1-200; echo FIRST-ERROR:; grep -n -m 1 -E 'error|Error|FAILED|Traceback|refus|STOP|Killed' $T/detach/$JOB.log $RO/run.log | cut -c1-300")
      echo "$tail" > "$D/watch-$A.dead"
      note "task 1469: the reference render on $A ended with rc $job before DONE, $n of 4 forwards saved. Last lines and first error: $(echo "$tail" | tail -n 8 | tr '\n' '|' | cut -c1-700) (whole tail: $D/watch-$A.dead)"
      exit 1
    fi
  else
    dead=0
  fi
  sleep 240
done

# ---- the finished clip: small files, the first pass from the box's own row, then the raw frames and the sheets
rsh "cd $RO && sha256sum ref.yuv > ref.sha256" || true
fetch --include run.log --include record.json --include held-box.jsonl --include progress.jsonl --include ref.sha256 --exclude '*' "$A:$RO/" "$F/"
grep -q '"video_shift": 12.0' "$F/record.json" || {
  note "task 1469 watcher: record.json from $A does not say video shift 12.0 ($(grep -o '"video_shift": [0-9.]*' "$F/record.json" | head -n 1)): not a shift 12 clip, nothing is measured (exit 1)"
  exit 1
}
mkdir -p "$PO"
if [ "$firstpass" = 0 ]; then
  line=$(boxrows "$PO/ROWS-box.txt")
  note "FIRST PASS held-ref shift 12 (task 1469; the box's own measure with the same tool, not yet the verdict: the frame sheets and the diff video come next): $line. Reference: the authors' Diffusers pipeline in float32 on $A's CPU, LightX2V 4 forwards, first+last pictures, video shift 12 (task 1438's reference ran shift 6), seed 44, 175 frames, 1344x768, same start noise as the device twin. Held frames of both: $PO/ROWS-box.txt"
  "$TTP" obligation progress o569 "task 1469: the reference clip is rendered and measured on $A: $line; rows in $PO/ROWS-box.txt" --task 1469 > /dev/null 2>&1
  firstpass=1; keep
fi
fetch --include ref.yuv --exclude '*' "$A:$RO/" "$F/"
if [ "$PHASE" = clip ]; then
  bash "$E/post1469.sh" "$F" >> "$LOG" 2>&1; prc=$?
  note "task 1469: the reference clip's raw frames are on blx04 and measured there beside the twin (post1469.sh rc $prc): $(head -c 400 "$PO/first-pass.txt" 2> /dev/null). Sheets, diff videos and rows: $PO (ROWS.txt, sheet-*.jpg, stack-ref.mp4, stack-twin.mp4, pair.mp4). The decodes after each forward still run on $A."
  "$TTP" obligation progress o569 "task 1469: $PO/ROWS.txt, sheets and diff videos of the reference clip beside its device twin (post rc $prc)" --task 1469 > /dev/null 2>&1
  say "phase clip done (post rc $prc)"
  exit 0
fi

# ---- DONE: the rows after each forward from the box, then every file (latents kept), then the measure again here
rsh "cd $RO && sha256sum ref.yuv x0-f[0-9].yuv > yuv.sha256" || true
fetch --include run.log --include record.json --include held-box.jsonl --include progress.jsonl --include yuv.sha256 --include 'x0-f*.pt' --include final-latents.pt --exclude '*' "$A:$RO/" "$F/"
if [ "$perfwd" = 0 ]; then
  boxrows "$PO/ROWS-box.txt" > /dev/null
  note "PER FORWARD held-ref shift 12 (task 1469; the box's own measure of x0 after each forward, decoded by the authors' decoder in float32): $(grep -h '^R3' "$PO/ROWS-box.txt" | tr '\n' ';' | cut -c1-800) Table: $PO/ROWS-box.txt"
  perfwd=1; keep
fi
refsum=$(grep ' ref.yuv$' "$F/yuv.sha256" | cut -c1-64)
for k in 1 2 3 4; do
  sum=$(grep " x0-f$k.yuv$" "$F/yuv.sha256" | cut -c1-64)
  [ -n "$sum" ] || continue
  if [ "$sum" = "$refsum" ]; then ln -f "$F/ref.yuv" "$F/x0-f$k.yuv"; else fetch --include "x0-f$k.yuv" --exclude '*' "$A:$RO/" "$F/"; fi
done
fetch --include 'frames/' --include 'frames/*.png' --exclude '*' "$A:$RO/" "$F/"
bash "$E/post1469.sh" "$F" >> "$LOG" 2>&1; prc=$?
note "task 1469: all decodes of the reference are on blx04 and measured there (post1469.sh rc $prc): $(head -c 300 "$PO/first-pass.txt" 2> /dev/null); $(grep -h '^R3 M:' "$PO/ROWS.txt" 2> /dev/null | head -c 200). Files: $PO"
"$TTP" obligation progress o569 "task 1469: $PO/ROWS.txt with the rows after each forward, sheets and diff videos (post rc $prc)" --task 1469 > /dev/null 2>&1
fetch --include 'forward*.pt' --exclude '*' "$A:$RO/" "$F/"
say "phase all done (post rc $prc); the forward files are in $F"
exit 0
