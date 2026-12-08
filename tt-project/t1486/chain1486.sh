#!/bin/bash
# FastH3 task 1486: the seven timing cells on yyz2-d35u08 as one model-free chain from blx04, one device job at a
# time through tt-buddy's broker there (task 1467's lane: gate1467.sh, run1467.sh, job1467.sh). From the project root:
#   ttp detach chain1486 --idle-ok "waits on the box's broker" -- bash tt-project/t1486/chain1486.sh
# Steps: 0 staging (stage1486.sh ship, setup, then status once a minute, 30 min at most); 1 one note to Quad and to
# tt-buddy when the first job is about to go; 2 the cells a1 pt a2 pa a3 pe pp (a* the author's branch, use case
# 1/2/3; p* our port: text, first frame, first+last; pp one profiled clip), box scripts tasks/t1486/<cell>.sh, each
# job 570 s (never more), tag q86<cell>r<try>, a new one for every send; 3 one end note, a last fetch, the DONE file.
# Before EACH job, start1467.sh's checks in its order: both owners' files say yes (gate1467.sh), ttp occupancy, no
# ssh in minutes ending 7, 8, 9, nobody holds a chip (job1467.sh holders, read only), the box lock is free, the gate
# again. A no in one of them, or a busy box lock: 60 s, then all of it again; no tag is used up.
# A job's code: 0 the cell is done; 7 (stopped on its time) the same cell again, a* up to 5 sends, p* up to 3, pp up
# to 2; 75 (not started) again after 120 s, at most 6 times a cell, not counted as a send; ANY other code ends the
# chain at once with no further job (it may be a chip fault). After every job: fetch1486.sh and a line in jobs.tsv.
# The chain gives up 10 hours after its start. It resets nothing, power-cycles nothing, changes no setting, calls no
# tt-device-mcp kill or reset, opens no device outside the broker's job, and signals processes by pid only.
# Stop it: `touch /home/smarton/fasth3/data/t1486/chain/STOP`, or TERM or INT to the chain (its pid: chain/pid).
# Either is seen within a minute: a running job's sender (ttp lock ... run1467.sh) gets a TERM by pid, which
# run1467.sh passes to the job on the box; no further job is sent; the chain ends as `stopped`, with the end note.
# State, /home/smarton/fasth3/data/t1486/chain/ (a relaunch reads it; a finished step or cell is never done again):
#   start                             the second this series started (the 10 hours count from it)
#   ship.done setup.done stage.done   the staging steps
#   note-start note-end               the two notes to Quad and tt-buddy, once each a series
#   <cell>.done                       a finished cell (its tag and the second)
#   jobs.tsv                          a line a job: epoch, PST time, cell, tag, rc, seconds (the tags count on from
#                                     its lines: never cut lines out of it)
#   STOP                              made by hand: see above (remove it before a relaunch)
#   DONE                              written last: done | failed <cell> rc N | stopped | timeout (wait1486.sh)
#   chain.log <tag>.log stage.log fetch.log gate.last occupancy.last holders.last pid old/
# A launch that finds no DONE goes on with the series that was cut: same start, no second start note, and a job
# that is still in the broker under the next tag is adopted (run1467.sh sends a tag once). A launch that finds DONE
# starts a new series over the cells not done yet: start, the note files and DONE move to old/, the send counts and
# the 10 hours start anew, and the owners are told again. To run a finished cell again, remove its <cell>.done too.
# `failed ship|setup|stage rc N` is the staging (rc 124: the setup on the box was not done after 30 min).
# It exits 0 whenever DONE is written; 2 no project root or state folder; 3 another chain1486 runs.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; E=tt-project/t1467; K=tt-project/t1486; BOX=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452
D=/home/smarton/fasth3/data/t1486/chain; CELLS="a1 pt a2 pa a3 pe pp"; BUDGET=570; QW=300; LIMIT=36000
mkdir -p $D/old || exit 2
old=$(head -c 12 $D/pid 2> /dev/null | tr -cd 0-9)
if [ -n "$old" ] && [ "$old" != $$ ] && { tr '\0' ' ' < /proc/$old/cmdline; } 2> /dev/null | grep -q 'chain1486\.sh'; then
  echo "chain1486: a chain runs already (pid $old): nothing started"; exit 3
fi
echo $$ > $D/pid

pst() { TZ=America/Los_Angeles date "$@"; }
say() { echo "chain1486 $(pst '+%H:%M:%S PST'): $*" | tee -a $D/chain.log; }
put() { printf '%s\n' "$2" > $D/.$1.tmp && mv -f $D/.$1.tmp $D/$1; }  # a state file, whole or not at all
nap() { sleep "$1" & wait $! 2> /dev/null; }                            # a sleep that a signal cuts
halt() { [ $STOPPED = 1 ] || [ -e $D/STOP ]; }                          # a stop is asked
over() { [ $(($(date +%s) - T0)) -ge $LIMIT ]; }
quiet() { while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do halt && return 1; nap 15; done; return 0; }
ndone() { local c n=0; for c in $CELLS; do [ ! -e $D/$c.done ] || n=$((n + 1)); done; echo $n; }
# jobs.tsv, this series only (lines from the series' start on): field F of the last line [of cell C]
lastof() { awk -F'\t' -v f="$1" -v c="${2:-}" -v t="$T0" '$1 >= t && (c == "" || $3 == c) { v = $f } END { print v }' $D/jobs.tsv; }
# count CELL all|sent|queue: the cell's lines of every series | this series' sends (rc not 75) | this series' rc 75
count() {
  awk -F'\t' -v c="$1" -v w="$2" -v t="$T0" \
    '$3 == c && (w == "all" || ($1 >= t && ((w == "queue") == ($5 == 75)))) { n++ } END { print n + 0 }' $D/jobs.tsv
}
tell() {  # STATE-FILE TEXT: the same note to both owner projects, once; a refused or queued note stops nothing
  local to
  [ ! -e $D/$1 ] || return 0
  for to in Quad tt-buddy; do
    say "note to $to: $($P/ttp note --to $to "${2:0:880} [Authored by AI]" 2>&1 < /dev/null | tr '\n' ' ' | cut -c1-160)"
  done
  put $1 "$(date +%s) $2"
}
fetch() {  # soft|hard: fetch1486.sh, one at a time. soft: a stop request does not wait for it (the end's fetch does)
  if [ -z "$FPID" ]; then
    bash $K/fetch1486.sh >> $D/fetch.log 2>&1 < /dev/null &
    FPID=$!
  fi
  while kill -0 $FPID 2> /dev/null; do
    [ $1 = hard ] || ! halt || return 0
    nap 5
  done
  wait $FPID; FETCH_RC=$?; FETCH_AT=$(date +%s); FPID=
  say "fetch rc $FETCH_RC: $(tail -n 1 $D/fetch.log | cut -c1-200)"
}
finish() {  # the DONE line: the end note (once, and only after a start note), a last fetch, DONE last
  local line=$1 n jobs tag rc res now box
  n=$(ndone)
  say "END $line; $n of 7 cells done"
  if [ -e $D/note-start ] && [ ! -e $D/note-end ]; then
    jobs=$(awk -F'\t' -v t="$T0" '$1 >= t { n++ } END { print n + 0 }' $D/jobs.tsv); tag=$(lastof 4); rc=$(lastof 5)
    case $line in
      done) res="all 7 parts are done" ;;
      stopped) res="it was stopped on request with $n of 7 parts done" ;;
      timeout) res="its 10 hours ran out with $n of 7 parts done" ;;
      *) res="it stopped itself at part $(echo "$line" | cut -d' ' -f2) (rc $(echo "$line" | cut -d' ' -f4)) with $n of 7 parts done" ;;
    esac
    case $rc in
      '' | 0 | 2 | 3 | 4 | 6 | 7 | 75 | 98) now="No job of ours runs there now." ;;
      *) now="The last job was cut or its link broke; it ends by itself inside its $BUDGET s." ;;
    esac
    box=$(grep -a 'box after' "$D/${tag:-none}.log" 2> /dev/null | tail -n 1 | sed 's/^.*box after: *//' | cut -c1-150)
    tell note-end "FYI, no action needed: FastH3 task #1486's series of device jobs on $BOX through tt-buddy's broker ended at $(pst '+%H:%M PST %m-%d'): $jobs jobs; $res. $now Nothing was reset or power-cycled and no setting was changed; files only under /mnt/raid/smarton. Last line of the box after a job: ${box:-none}."
  fi
  if [ -s $D/jobs.tsv ] && { [ -n "$FPID" ] || [ $FETCH_RC != 0 ] || [ $(($(date +%s) - FETCH_AT)) -ge 90 ]; }; then fetch hard; fi
  put DONE "$line"
  rm -f $D/pid
  exit 0
}
mark() {  # CELL: the cell's state file, then the obligation's progress line (its failure is ignored)
  local tag n
  tag=$(lastof 4 $1)
  put $1.done "$tag $(date +%s)"
  n=$(ndone)
  say "cell $1 done (tag $tag); $n of 7 cells done"
  $P/ttp obligation progress o569 "task 1486 chain on $BOX: cell $1 done (tag $tag, rc 0); $n of 7 cells done" > /dev/null 2>&1 < /dev/null || true
}
ready() {  # TAG: start1467.sh's checks, in its order. 0: the job may go (ADOPT=1: it is in the broker already); 1: not now (WHY)
  local tag=$1 h
  ADOPT=0
  WHY="an owner's file does not say yes (gate1467.sh, $D/gate.last)"
  bash $E/gate1467.sh $BOX > $D/gate.last 2>&1 < /dev/null || return 1
  WHY="ttp occupancy says the box is held"
  $P/ttp occupancy $BOX --step test > $D/occupancy.last 2>&1 < /dev/null || return 1
  WHY="a stop is asked"
  quiet || return 1   # no ssh of ours in the minutes of tt-buddy's reach check
  timeout 150 $P/ttp lock --shared $BOX -- $P/ssh -o BatchMode=yes -o ConnectTimeout=45 $BOX "bash $T/bin/job1467.sh holders h$tag" > $D/holders.last 2>&1 < /dev/null &
  wait $! 2> /dev/null
  halt && return 1
  h=$(tail -n 9 $D/holders.last | cut -c1-200)
  if echo "$h" | grep -q "^ours: job $tag "; then
    ADOPT=1
  elif ! echo "$h" | grep -q '^holders: none'; then
    WHY="the chips are held, a job of ours is in the broker, or the box gave no answer ($(echo "$h" | head -n 1 | cut -c1-110))"; return 1
  fi
  WHY="the box lock is busy (ttp lock --probe)"
  $P/ttp lock --probe $BOX > /dev/null 2>&1 < /dev/null || return 1
  WHY="an owner's file changed to no"
  bash $E/gate1467.sh $BOX > $D/gate.last 2>&1 < /dev/null || return 1
  return 0
}
job() {  # CELL TAG: one broker job under the exclusive box lock, the lane's form; sets RC, SECS and SENT (0: the lock was busy)
  local cell=$1 tag=$2 t0 n0 told=0
  t0=$(date +%s); n0=$(wc -l 2> /dev/null < $D/$tag.log || echo 0)
  BOX1467=$BOX RUN1467_QUEUE_S=$QW $P/ttp lock --timeout 60 $BOX -- timeout -k 10 $((QW + BUDGET + 240)) \
    bash $E/run1467.sh own $tag $BUDGET t1486/$cell.sh >> $D/$tag.log 2>&1 < /dev/null &
  CPID=$!
  while kill -0 $CPID 2> /dev/null; do
    if [ $told = 0 ] && halt; then
      told=1; say "a stop is asked: TERM to the job's sender (pid $CPID); run1467.sh passes it to the job on the box"
      kill -TERM $CPID 2> /dev/null
    fi
    nap 5
  done
  wait $CPID; RC=$?; CPID=
  SECS=$(($(date +%s) - t0)); SENT=1
  # ttp lock's own 75 (busy, paused or refused): run1467.sh never ran, so nothing was sent and the tag is not used
  if [ $RC = 75 ] && ! tail -n +$((n0 + 1)) $D/$tag.log | grep -aq '^run1467'; then SENT=0; fi
}

if [ -e $D/DONE ]; then
  now=$(date +%s)
  say "found DONE ($(head -c 80 $D/DONE)): a new series over the cells not done yet"
  for f in start note-start note-end DONE; do [ ! -e $D/$f ] || mv -f $D/$f $D/old/$f.$now; done
fi
T0=$(head -c 12 $D/start 2> /dev/null | tr -cd 0-9)
[ -n "$T0" ] || { T0=$(date +%s); put start $T0; }
touch $D/jobs.tsv
STOPPED=0; CPID=; FPID=; WHY=; ADOPT=0; RC=; SECS=0; SENT=0; FETCH_AT=0; FETCH_RC=1
trap 'STOPPED=1' TERM INT HUP
say "start (pid $$): series of $(pst -d @$T0 '+%H:%M PST %m-%d'), no job after $(pst -d @$((T0 + LIMIT)) '+%H:%M PST %m-%d'); $(ndone) of 7 cells done"

# step 0: staging (host CPU only on both sides; stage1486.sh keeps the lane's ssh rules itself)
stage() {  # STEP: one stage1486.sh call; a stop request does not wait for it (it ends by itself); sets RC
  bash $K/stage1486.sh $1 >> $D/stage.log 2>&1 < /dev/null &
  local p=$!
  while kill -0 $p 2> /dev/null; do halt && finish stopped; nap 5; done
  wait $p; RC=$?
}
if [ ! -e $D/stage.done ]; then
  for s in ship setup; do
    [ ! -e $D/$s.done ] || continue
    for i in 1 2 3 4; do  # both steps may be run again: ship goes on where it was cut, setup starts nothing twice
      halt && finish stopped
      stage $s
      say "staging: $s rc $RC (try $i of 4): $(tail -n 1 $D/stage.log | cut -c1-200)"
      [ $RC != 0 ] && [ $i -lt 4 ] || break
      nap 60
    done
    [ $RC = 0 ] || finish "failed $s rc $RC"
    put $s.done "$(date +%s)"
  done
  s0=$(date +%s)
  while :; do
    halt && finish stopped
    stage status
    case $RC in
      0) put stage.done "$(date +%s)"; say "staging: done: $(tail -n 1 $D/stage.log | cut -c1-200)"; break ;;
      3) say "staging: the setup on the box failed: $(tail -n 3 $D/stage.log | tr '\n' ' ' | cut -c1-300)"; finish "failed stage rc 3" ;;
    esac
    [ $(($(date +%s) - s0)) -lt 1800 ] || { say "staging: the setup on the box is not done after 30 min"; finish "failed stage rc 124"; }
    over && finish timeout
    nap 60
  done
fi

# steps 1 and 2: the cells; each turn decides from jobs.tsv, so a relaunch decides the same
for cell in $CELLS; do
  if [ -e $D/$cell.done ]; then say "cell $cell: done before ($(head -c 60 $D/$cell.done))"; continue; fi
  case $cell in a*) MAXS=5 ;; pp) MAXS=4 ;; *) MAXS=3 ;; esac
  why=
  while :; do
    last=$(lastof 5 $cell)
    if [ "$last" = 0 ]; then mark $cell; break; fi
    halt && finish stopped
    # any code but 0, 7 and 75 ends the chain: no further job (pp is the last cell, so its failure ends it the same way)
    case $last in '' | 7 | 75) ;; *) finish "failed $cell rc $last" ;; esac
    over && finish timeout
    sent=$(count $cell sent); tag=q86${cell}r$(($(count $cell all) + 1))
    [ $sent -lt $MAXS ] || { say "cell $cell: not done after $sent sends (each stopped on its time)"; finish "failed $cell rc 7"; }
    [ $(count $cell queue) -le 6 ] || { say "cell $cell: not started 7 times (rc 75)"; finish "failed $cell rc 75"; }
    if ! ready $tag; then
      halt && finish stopped
      [ "$WHY" = "$why" ] || say "cell $cell ($tag) waits, read again each minute: $WHY"
      why=$WHY; nap 60; continue
    fi
    why=
    halt && finish stopped
    tell note-start "FYI, no action needed: FastH3 task #1486 runs a series of device jobs on $BOX from now ($(pst '+%H:%M PST %m-%d')): up to about 16 jobs through tt-buddy's broker, one at a time, each at most $BUDGET s and ending by itself, and each sent only while Quad's box-status file and tt-buddy's list both say yes for the box (read before every job). No job is sent after $(pst -d @$((T0 + LIMIT)) '+%H:%M PST %m-%d'). No reset, no power cycle, no setting changed; files only under /mnt/raid/smarton. To stop it: a note to FastH3; the chain then stops within a minute (the running job is asked to end and no further one is sent). The end of the series is told the same way."
    if [ $ADOPT = 1 ]; then
      say "cell $cell: job $tag is in the broker already: adopted, nothing new is sent"
    else
      say "cell $cell: job $tag ($BUDGET s, send $((sent + 1)) of $MAXS) goes to the broker on $BOX"
      $P/ttp note "$(pst '+%H:%M PST %m-%d'): chain1486: device job own $tag ($BUDGET s, t1486/$cell.sh) goes to tt-buddy's broker on $BOX under the exclusive lock; both owners' files say yes; holders none." > /dev/null 2>&1 < /dev/null
    fi
    job $cell $tag
    if [ $SENT = 0 ]; then
      halt && finish stopped
      say "cell $cell ($tag): the box lock is busy (ttp lock exit 75): nothing sent, again in 60 s"; nap 60; continue
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$(pst '+%m-%d_%H:%M:%S_PST')" $cell $tag $RC $SECS >> $D/jobs.tsv
    say "cell $cell ($tag) rc $RC after $SECS s: $(grep -aE 'job1467 .*(DONE|STOPPED|FAILED|signal|not started|cancelled|queue)|run1467: (broker|the broker|no |an owner)' $D/$tag.log | tail -n 2 | cut -c1-240 | tr '\n' ' ')"
    halt || fetch soft
    if [ $RC = 75 ] && ! halt; then say "cell $cell: the job did not start (rc 75): sent again in 120 s"; nap 120; fi
  done
done
finish done
