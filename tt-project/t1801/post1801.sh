#!/bin/bash
# post1801.sh (task 1801, labels t1801t-served = text cafe and t1801e-served = first+last): the reads of the 30 timed
# clips (seeds 42-44, each as f6-dense = the twin, f6-t2, f4-dense, f4-s23, f4-s24), modelled on task 1781's
# post1781b.sh. Nothing is encoded on the project host: the crf 23 re-encodes (task 1781's enc1781a.py, unchanged) and
# the pairs with their difference pages (pair1801.py) are made on the box with PyAV of the lane's venv, each a CPU-only
# step under the box's lock with the lane's READY/HOLD check, and fetched.
# Run on the project host when chain1801.sh has ended with its clips here ($C/DONE), NOT inside fasth3-cpu (the host
# reads go through fasth3-cpu from here; an ssh started inside it could keep the task's CPU lock). Started by:
#   ttp detach t1801-post --idle-ok "waits on the yyz2-c21u08 lock" -- bash <this file>
#   bash post1801.sh rows     only rows.txt, ROWS.txt and PATHS.txt again, from the reads that are there
#   (bash post1801.sh reads   the host reads alone; called from here through fasth3-cpu)
# Steps: 1 crf 23 on the box, fetched, checked by sha256 ($E/SHA-OK) -> 2 pairs on the box (f6-dense | arm for f6-t2,
# f4-dense, f4-s23, f4-s24, every seed, both kinds: 24 pairs to $PA, and 24 difference pages to $DF: the colour pair
# on top, each clip's frame-to-frame difference under it), fetched, checked by sha256 ($PA/SHA-OK) -> 3 host reads:
# text still-area flicker (t1700/flicker1634c.py, the twin as base), first+last windows (chat-run/first.py,
# fine1781a.py), brightness of line (4) (luma1781b.py), audio (audio1801.py), READ-DONE, background (t990/bgstab.py),
# BG-DONE, frame sheets (sheet1781a.py: f6-dense | arm, $SH/<request>-<arm>.jpg) -> 4 rows.txt (rows1801.py),
# ROWS.txt (the two ROWS lines and the FASTEST line), PATHS.txt, DONE.
# VBench is NOT run here: this file only has vb1801.sh write its lists; the scorer is started by itself with the
# command vb1801.sh prints, and `bash post1801.sh rows` afterwards puts its scores into the rows. Line (5), the look
# at the sheets, is read from $W/LOOK.txt (one line a clip: <label>-<token> ok|miss <what is seen>), then
# `bash post1801.sh rows` again.
# A start after a stop resumes: a finished output is skipped. If the pairs step fails or the box says not now, the
# host reads and the rows are still made and the exit says so.
# The fetches go through `ttp copy -- rsync` (POST1801_COPY=plain: task 1781's plain rsync at nice 19); a copy that
# fails three times is tried once more the plain way. Unchanged helpers of task 1781 are used from its kit ($K81).
# Log: $W/post.log. Last line: POST1801 DONE rc=<code>. Exit: 0 whole, 1 a step failed, 2 not ready or wrong call,
# 75 the box said not now (start again later). No reset, no kill by name, no sudo.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; PY=$R/python_env/bin/python
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
K81=$P/worktrees/t1781/tt-project/t1781   # task 1781's kit, read only: enc1781a.py, fine1781a.py, luma1781b.py, sheet1781a.py
D=/home/smarton/fasth3/data/flash-4step; C=$D/chain; E=$D/enc23; W=$D/rows; LOG=$W/post.log
PRV=/home/smarton/fasth3/private/flash-4step; PA=$PRV/pairs; DF=$PRV/diff; SH=$PRV/sheets
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; X=$T/t1801
TTP=${TTP_RUN_BIN:-$P/harness/bin}/ttp; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png; PICL=/home/smarton/fasth3/data/t1444/frames/ex4-last.png
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
LT=t1801t-served; LE=t1801e-served
SEEDS=(42 43 44)
ARM=(f6-dense f6-t2 f4-dense f4-s23 f4-s24); AF=(6 6 4 4 4); AD=(5 2 3 1 0)   # arm 0 is the twin
NCLIP=30; NPAIR=24
MODE=${1:-all}
case $MODE in all|reads|rows) ;; *) sed -n '2,28p' "$0"; exit 2 ;; esac
mkdir -p $W $E $D/bgviz $D/joblogs $SH $PA $DF || exit 2
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
fin(){ echo "POST1801 DONE rc=$1" | tee -a $LOG; exit $1; }
inside_cpu(){ case "$(readlink /proc/$$/fd/8 2>/dev/null)" in */fasth3-score/cpu.t*) return 0 ;; esac; return 1; }
lab(){ [ $1 = t ] && echo $LT || echo $LE; }
tok(){ # tok <t|e> <arm index> <seed>: the clip's token
  local sc=st1; [ $1 = e ] && sc=ex4
  echo "${sc}s-n243-f${AF[$2]}-$1-s$3-d${AD[$2]}"
}
toks(){ # toks <t|e>: the 15 timed tokens of a kind, comma separated (no warm-up clip)
  local i s o=
  for i in 0 1 2 3 4; do for s in "${SEEDS[@]}"; do o="$o,$(tok $1 $i $s)"; done; done
  echo "${o#,}"
}
req(){ [ $1 = t ] && echo text-cafe-s$2 || echo first-last-s$2; }   # the request's name (pair1801.py makes the same)
exp(){ local l; l=$(lab $1); echo "$D/out/$l/$l-$(tok $1 $2 $3).mp4"; }   # exp <t|e> <arm index> <seed>: the export
c23(){ local l; l=$(lab $1); echo "$E/$l-$(tok $1 $2 $3)-crf23.mp4"; }     # the crf 23 clip

rows(){ # rows.txt, ROWS.txt and PATHS.txt from the records and the reads that are there (reads files only)
  local n
  $PY -I $K/rows1801.py > $W/rows.tmp 2>> $LOG < /dev/null && mv $W/rows.tmp $W/rows.txt || { say "FAILED rows (rows1801.py)"; return 1; }
  { grep -a '^ROWS flash 4-step text: ' $W/rows.txt | tail -n 1
    grep -a '^ROWS flash 4-step first+last: ' $W/rows.txt | tail -n 1
    grep -a '^FASTEST flash 4-step holding the lines: ' $W/rows.txt | tail -n 1; } > $W/ROWS.txt
  grep -a '^PATHS flash 4-step: ' $W/rows.txt | tail -n 1 > $W/PATHS.txt
  [ "$(wc -l < $W/ROWS.txt)" -eq 3 ] && [ -s $W/PATHS.txt ] || { say "FAILED rows: no ROWS, FASTEST or PATHS line in $W/rows.txt"; return 1; }
  say "rows: $W/rows.txt ($(wc -l < $W/rows.txt) lines), $W/ROWS.txt, $W/PATHS.txt"
  n=$(grep -ac '^CPU-NEED ' $W/rows.txt)
  [ "$n" = 0 ] || say "rows: $n clips need CPU scoring (a line within 0.002 of its bar): bash $K/vb1801.sh cpu"
  return 0
}

reads(){ # the host reads; every call here runs inside fasth3-cpu (4 threads, nice 19, CPUs 16-23)
  local q s i t o a bad=0
  say "reads start"
  # text: the twin f6-dense of the same seed is the base (its own still area and the arm's own are both in the row)
  for s in "${SEEDS[@]}"; do for i in 1 2 3 4; do t=$(tok t $i $s); o=$W/flicker-$t-crf23
    [ -s $o.json ] || { $PY -I $P/t1700/flicker1634c.py $P/t1538 $o.tmp.json $(c23 t 0 $s) $(c23 t $i $s) >> $LOG 2>&1 < /dev/null && mv $o.tmp.json $o.json; }
    [ -s $o.json ] && say "flicker $t done" || { say "FAILED flicker $t"; bad=$((bad+1)); }
  done; done
  # first+last: the two fixed windows of first.py on each crf 23 clip (two decimals, luma), then with four decimals
  a=()
  for s in "${SEEDS[@]}"; do for i in 0 1 2 3 4; do t=$(tok e $i $s); o=$W/first-$t-crf23
    [ -s $o.txt ] || { $PY -I /home/smarton/chat-run/first.py $PIC $(c23 e $i $s) > $o.tmp 2>> $LOG < /dev/null && mv $o.tmp $o.txt; }
    [ -s $o.txt ] && say "first $t done" || { say "FAILED first $t"; bad=$((bad+1)); }
    a+=("$t=$(c23 e $i $s)")
  done; done
  $PY -I $K81/fine1781a.py $W/fine.json "${a[@]}" >> $LOG 2>&1 < /dev/null && say "fine done" || { say "FAILED fine (fine1781a.py)"; bad=$((bad+1)); }
  # first+last, line (4): the brightness fit against the start picture and the last frame against the last picture,
  # on the exports (raw clips)
  a=()
  for s in "${SEEDS[@]}"; do for i in 0 1 2 3 4; do a+=("$(tok e $i $s)=$(exp e $i $s)"); done; done
  $PY -I $K81/luma1781b.py $W/luma.json $PIC $PICL "${a[@]}" >> $LOG 2>&1 < /dev/null && say "luma done" || { say "FAILED luma (luma1781b.py)"; bad=$((bad+1)); }
  # audio of every export by its own quality (silent, clipped, cut short are judged by rows1801.py)
  a=()
  for q in t e; do for s in "${SEEDS[@]}"; do for i in 0 1 2 3 4; do a+=("$(tok $q $i $s)=$(exp $q $i $s)"); done; done; done
  $PY -I $K/audio1801.py $W/audio.json "${a[@]}" >> $LOG 2>&1 < /dev/null && say "audio done" || { say "FAILED audio (audio1801.py)"; bad=$((bad+1)); }
  say "READ-DONE"
  rows > /dev/null 2>&1   # the rows so far, while the background and the sheets are made
  # background: each arm's export against the twin's export of the same kind and seed
  : > $W/bg.pairs.tmp
  for q in t e; do for s in "${SEEDS[@]}"; do for i in 1 2 3 4; do
    echo "$(tok $q $i $s) $(exp $q 0 $s) $(exp $q $i $s)" >> $W/bg.pairs.tmp
  done; done; done
  mv $W/bg.pairs.tmp $W/bg.pairs
  if [ ! -s $W/bg.jsonl ] || [ "$(wc -l < $W/bg.jsonl)" != "$(wc -l < $W/bg.pairs)" ]; then
    [ -s $W/bg.jsonl ] && [ ! -e $W/bg.tmp ] && mv $W/bg.jsonl $W/bg.tmp  # bgstab skips the labels that are there
    $PY -I $P/t990/bgstab.py --pairs $W/bg.pairs --out $W/bg.tmp --viz $D/bgviz > $W/bg.log 2>&1 < /dev/null && mv $W/bg.tmp $W/bg.jsonl
  fi
  if [ -s $W/bg.jsonl ] && [ "$(wc -l < $W/bg.jsonl)" = "$(wc -l < $W/bg.pairs)" ]; then say "BG-DONE rows $(wc -l < $W/bg.jsonl)"
  else say "FAILED background (see $W/bg.log)"; bad=$((bad+1)); fi
  # frame sheets from the exports: frames 8, 60, 120, 180, 240; f6-dense | arm, one sheet an arm clip
  for q in t e; do for s in "${SEEDS[@]}"; do for i in 1 2 3 4; do o=$SH/$(req $q $s)-${ARM[$i]}
    if [ ! -s $o.jpg ]; then
      $PY -I $K81/sheet1781a.py $o.tmp.jpg "f6-dense=$(exp $q 0 $s)" "${ARM[$i]}=$(exp $q $i $s)" >> $LOG 2>&1 < /dev/null && mv $o.tmp.jpg $o.jpg
    fi
    [ -s $o.jpg ] && say "sheet $o.jpg" || { say "FAILED sheet $o.jpg"; bad=$((bad+1)); }
  done; done; done
  say "SHEETS-DONE"
  rows || bad=$((bad+1))
  [ $bad -eq 0 ]
}

pre(){ # the pre-submit checks: a live stream on the box (occupancy) or serving's warm-cover says not now: stay off
  local n=0 rc
  while :; do
    $TTP occupancy $BOX --step test >> $LOG 2>&1; rc=$?
    [ $rc -ne 75 ] && { $P/harness/bin/fasth3-warm-cover $BOX >> $LOG 2>&1 || rc=75; }
    [ $rc -ne 75 ] && return 0
    n=$((n+1)); [ $n -ge 30 ] && return 75
    sleep 60
  done
}
box(){ # box <tag> <command on the box>: a CPU-only lane step under the box's lock; the lane must be open (READY, no HOLD)
  local tag=$1 cmd=$2 rc n=0
  while :; do
    $TTP lock --cpu --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $cmd" >> $D/joblogs/$tag.log 2>&1; rc=$?
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then n=$((n+1)); [ $n -ge 24 ] && break; say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; sleep 30; continue; fi
    break
  done
  say "$tag rc=$rc"; return $rc
}
put(){ # put <tag> <file here>: the file to $X on the box, under the box's lock
  local i
  for i in 1 2 3; do
    $TTP lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $2 $BOX:$X/ >> $D/joblogs/$1.log 2>&1 && return 0
    sleep 45
  done
  return 1
}
fetch(){ # fetch <folder on the box> <include pattern> <folder here>: files of this task only
  local n=0
  if [ "${POST1801_COPY:-copy}" != plain ]; then
    while [ $n -lt 3 ]; do
      nice -n 19 $TTP copy -- rsync -a --partial --timeout=120 --bwlimit=50000 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" \
        --include="$2" --exclude='*' $BOX:$1/ $3/ >> $LOG 2>&1 && return 0
      n=$((n+1)); sleep 20
    done
    say "fetch of $1 through ttp copy failed 3 times: one try with plain rsync"; n=2
  fi
  while [ $n -lt 3 ]; do
    nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" --include="$2" --exclude='*' \
      $BOX:$1/ $3/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  return 1
}
shas(){ # shas <job log> <name pattern (ERE)>: the box's sha256 lines of those names, the last one of each name
  grep -aE "^[0-9a-f]{64}  $2\$" $1 | awk '{h[$2]=$1} END{for(k in h) print h[k]"  "k}' | sort -k2
}

enc23(){ # 1. crf 23 on the box, then the fetch; $E/SHA-OK says the 30 clips here are the box's by sha256
  local ST tag sum rc q i s f one="timeout 420 nice -n 19 ionice -c3 $T/venv/bin/python -I $X/enc1781a.py $X/enc23"
  ST=$(date +%m%d-%H%M%S); tag=enc1801-$ST
  pre || { say "occupancy or warm-cover said not now for 30 min: nothing sent to $BOX"; return 75; }
  put $tag $K81/enc1781a.py || { say "FAILED: enc1781a.py could not be copied to $BOX:$X (see $D/joblogs/$tag.log)"; return 1; }
  sum=$(sha256sum $K81/enc1781a.py | cut -c1-64)
  box $tag "cd $X && echo SUM \$(sha256sum enc1781a.py | cut -c1-64) && mkdir -p $X/enc23 && $one $X/out/$LT $LT $(toks t) && $one $X/out/$LE $LE $(toks e) && cd $X/enc23 && sha256sum $LT-*-crf23.mp4 $LE-*-crf23.mp4 && echo ENC-OK"; rc=$?
  if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then say "crf 23: the box's lock, lane or ssh said not now 24 times: start again later"; return 75; fi
  grep -aq "^SUM $sum\$" $D/joblogs/$tag.log || { say "FAILED: enc1781a.py on $BOX is not task 1781's by sha256 (see $D/joblogs/$tag.log)"; return 1; }
  { [ $rc -eq 0 ] && grep -aq '^ENC-OK$' $D/joblogs/$tag.log; } || { say "FAILED: crf 23 on the box, rc $rc: $(grep -aE 'FAILED|Error|Traceback' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)"; return 1; }
  grep -a '^ENC' $D/joblogs/$tag.log >> $LOG
  shas $D/joblogs/$tag.log "t1801[te]-served-.*-crf23\.mp4" > $E/box.sha256
  [ "$(wc -l < $E/box.sha256)" -ge $NCLIP ] || { say "FAILED: the box named $(wc -l < $E/box.sha256) crf 23 clips, not $NCLIP"; return 1; }
  fetch $X/enc23 "t1801?-served-*-crf23.mp4" $E || { say "FAILED: fetch of the crf 23 clips (start again: the encode is skipped on the box)"; return 1; }
  (cd $E && sha256sum -c --quiet box.sha256) >> $LOG 2>&1 || { say "FAILED: a fetched crf 23 clip is not the box's by sha256 (start again)"; return 1; }
  for q in t e; do for i in 0 1 2 3 4; do for s in "${SEEDS[@]}"; do f=$(c23 $q $i $s)
    [ -s $f ] || { say "FAILED: no $f"; return 1; }
  done; done; done
  now > $E/SHA-OK; say "crf 23: $NCLIP clips made on $BOX and fetched to $E"
}

pairs(){ # 2. the pairs and their difference pages on the box, then the fetch; $PA/SHA-OK says both sets here are the box's by sha256
  local ST tag sum rc round=0 q i s r
  sum=$(sha256sum $K/pair1801.py | cut -c1-64)
  while :; do # pair1801.py stops starting pairs after 480 s and ends with 7: the same step is sent again and goes on
    round=$((round+1)); ST=$(date +%m%d-%H%M%S); tag=pair1801-$ST
    pre || { say "occupancy or warm-cover said not now for 30 min: the pairs are not made (round $round)"; return 75; }
    put $tag $K/pair1801.py || { say "FAILED: pair1801.py could not be copied to $BOX:$X (see $D/joblogs/$tag.log)"; return 1; }
    box $tag "cd $X && echo SUM \$(sha256sum pair1801.py | cut -c1-64) && mkdir -p $X/pairs $X/diff && timeout 560 nice -n 19 ionice -c3 $T/venv/bin/python -I $X/pair1801.py $X/pairs $X/diff $X/out && cd $X/pairs && sha256sum *-right.mp4 && cd $X/diff && sha256sum *-right-diff.mp4 && echo PAIR-OK"; rc=$?
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then say "pairs: the box's lock, lane or ssh said not now 24 times: start again later"; return 75; fi
    grep -aq "^SUM $sum\$" $D/joblogs/$tag.log || { say "FAILED: pair1801.py on $BOX is not the kit's by sha256 (see $D/joblogs/$tag.log)"; return 1; }
    grep -a '^PAIR' $D/joblogs/$tag.log >> $LOG
    if { [ $rc -eq 7 ] || [ $rc -eq 124 ]; } && [ $round -lt 5 ]; then say "pairs: round $round used its time up (rc $rc): the step is sent again for the pairs that are left"; continue; fi
    break
  done
  { [ $rc -eq 0 ] && grep -aq '^PAIR-OK$' $D/joblogs/$tag.log; } || { say "FAILED: pairs on the box, rc $rc after $round rounds: $(grep -aE 'FAILED|Error|Traceback' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)"; return 1; }
  shas $D/joblogs/$tag.log "[a-z0-9-]+-f6-dense-left-[a-z0-9-]+-right\.mp4" > $PA/box.sha256
  shas $D/joblogs/$tag.log "[a-z0-9-]+-f6-dense-left-[a-z0-9-]+-right-diff\.mp4" > $DF/box.sha256
  [ "$(wc -l < $PA/box.sha256)" -ge $NPAIR ] || { say "FAILED: the box named $(wc -l < $PA/box.sha256) pairs, not $NPAIR"; return 1; }
  [ "$(wc -l < $DF/box.sha256)" -ge $NPAIR ] || { say "FAILED: the box named $(wc -l < $DF/box.sha256) difference pages, not $NPAIR"; return 1; }
  fetch $X/pairs "*-f6-dense-left-*-right.mp4" $PA || { say "FAILED: fetch of the pairs (start again: the pairs are skipped on the box)"; return 1; }
  fetch $X/diff "*-f6-dense-left-*-right-diff.mp4" $DF || { say "FAILED: fetch of the difference pages (start again: they are skipped on the box)"; return 1; }
  (cd $PA && sha256sum -c --quiet box.sha256) >> $LOG 2>&1 || { say "FAILED: a fetched pair is not the box's by sha256 (start again)"; return 1; }
  (cd $DF && sha256sum -c --quiet box.sha256) >> $LOG 2>&1 || { say "FAILED: a fetched difference page is not the box's by sha256 (start again)"; return 1; }
  for q in t e; do for s in "${SEEDS[@]}"; do for i in 1 2 3 4; do r=$(req $q $s)-f6-dense-left-${ARM[$i]}-right
    [ -s $PA/$r.mp4 ] && [ -s $DF/$r-diff.mp4 ] || { say "FAILED: $r is not whole in $PA and $DF"; return 1; }
  done; done; done
  now > $PA/SHA-OK; say "pairs: $NPAIR pairs to $PA and $NPAIR difference pages to $DF, made on $BOX in $round rounds"
}

if [ $MODE != all ]; then # reads and rows run inside fasth3-cpu: called without, they take it themselves (once)
  [ -n "${POST1801_CPU:-}" ] || inside_cpu || { export POST1801_CPU=1; exec $CPU bash $K/post1801.sh $MODE; }
  if [ $MODE = reads ]; then reads; exit $?; fi
  rows || exit 1; cat $W/ROWS.txt $W/PATHS.txt; exit 0
fi

cd $R || exit 2
say "post1801 starts (pid $$, kit $K)"
if inside_cpu; then say "started inside fasth3-cpu: start it without (the host reads take fasth3-cpu themselves)"; fin 2; fi
[ -e $C/DONE ] || { say "the chain has not written $C/DONE: nothing is run"; fin 2; }
n=0
for q in t e; do for i in 0 1 2 3 4; do for s in "${SEEDS[@]}"; do f=$(exp $q $i $s)
  [ -s $f ] && [ -s ${f%.mp4}.json ] || { say "clip or record not here: ${f%.mp4} (.mp4, .json)"; n=$((n+1)); }
done; done; done
[ $n -eq 0 ] || { say "$n of $NCLIP clips are not whole here: nothing is run"; fin 2; }
for f in $PY $TTP $CPU $PIC $PICL $P/t1700/flicker1634c.py $P/t1538/measure1534.py $P/t990/bgstab.py /home/smarton/chat-run/first.py \
         $K81/enc1781a.py $K81/fine1781a.py $K81/luma1781b.py $K81/sheet1781a.py $K/pair1801.py $K/audio1801.py $K/rows1801.py $K/vb1801.sh; do
  [ -s $f ] || { say "missing: $f: nothing is run"; fin 2; }
done
bash $K/vb1801.sh list >> $LOG 2>&1 < /dev/null || say "the VBench lists were not written (bash $K/vb1801.sh list)"

# 1. crf 23 on the box and its fetch: the host reads need them
if [ ! -e $E/SHA-OK ]; then enc23; rc=$?; [ $rc -eq 0 ] || fin $rc
else say "crf 23 clips here before ($E/SHA-OK)"; fi

# 2. the pairs on the box and their fetch: a miss here does not hold the reads back
PRC=0
if [ ! -e $PA/SHA-OK ]; then pairs; PRC=$?
else say "pairs here before ($PA/SHA-OK)"; fi

# 3 and 4. the host reads and the rows, inside fasth3-cpu (one process, one read at a time)
POST1801_CPU=1 $CPU bash $K/post1801.sh reads; rc=$?
cat $W/ROWS.txt $W/PATHS.txt 2>/dev/null
[ $rc -eq 0 ] || { say "a read failed (see the FAILED lines in $LOG); rows.txt holds what is there"; fin 1; }
[ $PRC -eq 0 ] || { say "the reads and the rows are whole; the pairs are not (rc $PRC): start again for the pairs alone"; fin $PRC; }
now > $W/DONE
fin 0
