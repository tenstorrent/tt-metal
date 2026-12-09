#!/bin/bash
# task 1659: the model-free chain of the CPU reference render (the authors' ref2va code with HyperFlow 8 step v1.0 and our
# anchored first + last pictures of ex4, seed 44, 243 frames).
# It waits for a route to a CPU host of the machine list that reads free, reads the host free twice, tells
# the owners, records the change, stages, starts the self-ending job there, notes each kept forward and
# fetches the clip. It opens no clip, judges nothing and writes no duration or rate. Rerun it after a
# reboot: the markers in $M make each step run once and the job on the box is adopted, not started twice.
# Ends: `$M/fetched` (the clip is here), `$M/FAILED` (why, with the log's last lines) or `$M/DEADLINE`.
set -u
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1659
STAGE=$D/stage/fasth3-t1659
F=$D/ref-hfr-fl-s44
M=$D/started
LOG=$D/go1659.log
T=${T:-/mnt/raid/smarton/fasth3-c21u08/cpu1659}  # as task 1542 (coordinator, 00:45 EST 12-09): on yyz2-c21u08, under FastH3's lane folder there
CAND=${CAND:-"yyz2-c21u08"}  # as task 1542; it read free at 11:20 EST 12-09 (yyz2-d26u08 and yyz2-c31u02 hold other renders)
# user msg 4245: these ten boxes go to a customer; nothing of ours starts on them, whatever CAND or a marker says
GONE="yyz2-b20u08 yyz2-c28u02 yyz2-c31u08 yyz2-d27u08 yyz2-c21u02 yyz2-d30u20 yyz2-b20u20 yyz2-d35u08 yyz2-d26u02 yyz2-c28u08"
MEM_GB=${MEM_GB:-240}; DISK_GB=${DISK_GB:-260}  # the render peaks at about 190 GB; the weights fetched there take about 140 GB, and 100 GB of the disk stays free
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}  # at most 24 threads on the highest-numbered CPUs (of 64)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$M" "$F"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
est() { TZ=America/Toronto date '+%H:%M %Z %m-%d'; }
tell() {  # $1 key, $2 text: one progress line for the task and for order o569
  "$TTP" note "$2" > /dev/null 2>&1 || "$TTP" progress report result --key "$1" "$2" > /dev/null 2>&1
  "$TTP" obligation progress o569 "$2" --task 1659 > /dev/null 2>&1
  say "told: $2"
}
fail() {  # $1 reason: the end marker a standard wake reads
  { echo "$1"; echo "--- last status"; cat "$D/go1659.status" 2> /dev/null | tail -n 34; } > "$M/FAILED.tmp"; mv "$M/FAILED.tmp" "$M/FAILED"
  say "FAILED: $1"; exit 4
}
deadline() {  # $1 file, $2 seconds, $3 what
  [ -f "$1" ] || echo $(( $(date +%s) + $2 )) > "$1"
  if [ "$(date +%s)" -ge "$(head -c 20 "$1")" ]; then echo "$3" > "$M/DEADLINE"; say "DEADLINE: $3"; exit 3; fi
}
look() {  # $1 alias: one read-only look at the host (look1659.sh)
  timeout 90 $SSH "$1" bash -s < "$R/tt-project/t1659/bean/look1659.sh"
}
free() {  # $1 alias: 0 when every free rule holds now; the reason is left in $why
  local a=$1 l mem disk row
  UPD=
  case " $GONE " in *" $a "*) why="$a: withdrawn (user msg 4245)"; return 1 ;; esac
  "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$a\"" || { why="$a: not in machines.allowed"; return 1; }
  # FastH3's own queue on yyz2-c31u02 (coordinator, 16:15 PST 12-08): tasks 1536, 1495, then 1542 and this task after it, one render at a time;
  # the coordinator wakes the next one, and that wake writes the turn file. Without it this chain never takes the host.
  [ "$a" != yyz2-c31u02 ] || [ -e "$D/turn-$a" ] || { why="$a: FastH3's queue on this host (tasks 1536, 1495, then 1542 and this task after it): not our turn (no file turn-$a)"; return 1; }
  l=$(python3 -I "$R/tt-project/t1446/boxok1446.py" "$a" 2>&1 | tail -n 1)
  UPD=$(echo "$l" | sed -n 's/.*tsv \[[^]]*updated=\([^];]*\).*/\1/p'); l=$(echo "$l" | cut -c1-200)
  row=$l
  l=$(look "$a") || { why="$a: no route (ssh failed)"; return 1; }
  why="$a: $l"
  # the coordinator's rule for yyz2-c21u08 (00:45 EST 12-09): Quad's row free, or no soak of theirs runs (the soak unit
  # is not active and no process outside FastH3's folders holds a chip); such a look counts as a write of its own
  case $row in ok:*) ;; *)
    if [ "$a" = yyz2-c21u08 ] && echo "$l" | grep -q 'soak=0 chip=0 '; then UPD="look $(date +%s)"
    else why="$a: box rows: $row | $l"; return 1; fi ;;
  esac
  # another owner's load over half the CPUs: the box cannot take it now (read before our render starts)
  [ "$(echo "$l" | sed -n 's/.* load=\([0-9]*\) .*/\1/p')" -le $(( $(echo "$l" | sed -n 's/.* cpus=\([0-9]*\) .*/\1/p') / 2 )) ] || return 1
  echo "$l" | grep -q -- "host=[a-z0-9-]*-${a#yyz2-} " || return 1
  echo "$l" | grep -q 'raid=1 ' || return 1
  echo "$l" | grep -q 'otherref=0 ' || return 1
  echo "$l" | grep -q 'big=\[\]' || return 1
  mem=$(echo "$l" | sed -n 's/.* mem=\([0-9]*\) .*/\1/p'); disk=$(echo "$l" | sed -n 's/.* disk=\([0-9]*\) .*/\1/p')
  [ "${mem:-0}" -ge "$MEM_GB" ] && [ "${disk:-0}" -ge "$DISK_GB" ] || return 1
  "$TTP" occupancy "$a" --step test > "$D/go1659.occ" 2>&1; [ $? = 75 ] && { why="$a: occupancy held: $(head -c 160 "$D/go1659.occ")"; return 1; }
  return 0
}
waitfree() {  # $1 the aliases to try; the alias is left in $A. A host is taken after two free looks in a row that are
  # at least 3 minutes apart and come from two writes of Quad's row (the coordinator's order to task 1495 of 05:50 PST
  # 12-08, kept here too: a free row can be a 2-minute gap between two of Quad's steps)
  local a n f1 now last=
  while :; do
    deadline "$D/go1659.host-deadline" "${HOST_WAIT_S:-64800}" "no CPU host of the machine list read free with a working route ($last)"
    for a in $1; do
      if free "$a"; then
        f1=$(grep -s '|' "$D/go1659.free.$a" | head -n 1); now=$(date +%s); n=1
        if [ -z "$f1" ]; then echo "$now|$UPD" > "$D/go1659.free.$a"
        elif [ "${f1#*|}" != "$UPD" ] && [ $((now - ${f1%%|*})) -ge ${LOOK_GAP_S:-180} ]; then n=2; fi
      else n=0; rm -f "$D/go1659.free.$a"; fi
      [ "$why" != "$(cat "$D/go1659.last.$a" 2> /dev/null)" ] && { say "look: $why (free looks $n; Quad's row written ${UPD:-?})"; echo "$why" > "$D/go1659.last.$a"; }
      last=$why
      [ $n -ge 2 ] && { A=$a; rm -f "$D"/go1659.free.*; return 0; }
    done
    sleep 95
  done
}
if [ "${1:-}" = --probe ]; then  # the task's wake check (coordinator update of 18:26 EST 12-08): one look, starts nothing
  for a in $CAND; do free "$a" && { echo "task 1659: $a reads free now: relaunch the chain to stage the render there"; exit 0; }; echo "$why" > "$D/go1659.probe.$a"; done
  echo "task 1659: waits for $CAND to read free (no soak or chip holder of another owner, memory, disk, load, no other render)"; exit 1
fi
launch() {
  timeout 60 $SSH "$A" "mkdir -p $T/detach && cd $T/detach && rm -f bean-ref.rc && { setsid nohup bash -c 'env CPUS=$CPUS THREADS=$THREADS NEED_GB=$MEM_GB bash $T/bin/job1659.sh >> bean-ref.log 2>&1; echo \$? > bean-ref.rc' > /dev/null 2>&1 < /dev/null & }" < /dev/null
}

[ -e "$M/fetched" ] && { say "already fetched"; exit 0; }
[ -e "$M/FAILED" ] || [ -e "$M/DEADLINE" ] && { say "an end marker is in $M: a worker reads it first"; exit 0; }
[ -s "$STAGE/MANIFEST.sha256" ] || fail "the local stage $STAGE is missing: run stage1659.sh first"

# 1. the host
if [ -s "$M/host" ]; then A=$(head -c 40 "$M/host"); else
  waitfree "$CAND"; echo "$A" > "$M/host"; say "host: $A ($why)"
fi
case " $GONE " in *" $A "*) fail "the host marker names $A, a box withdrawn by user msg 4245: move $M aside first" ;; esac
BOX=$(echo "$A" | sed 's/^yyz2-/bh-glx-803-/')
if [ ! -e "$M/told" ]; then
  txt="FYI, no action needed: FastH3 task 1659 starts one host-CPU-only render on $A ($BOX) at $(est): the authors' H3 reference-pictures code with the HyperFlow 8-step adapter, one 10 s clip, under a day, $THREADS threads pinned to CPUs $CPUS at nice 19, folder $T, up to 190 GB of memory and about 150 GB under $T (public weights fetched there without a token), no chip access and no reset. It ends by itself and its folder is removed after the fetch. To pause it: touch $T/stop (it leaves within about 25 minutes, after its next saved state). It also writes that stop file itself when a process that is not FastH3's holds a chip. Say stop and we stop at the saved state. [Authored by AI]"
  for p in Quad; do "$TTP" note --to "$p" "$txt" >> "$LOG" 2>&1 || say "note to $p not filed (rc $?)"; done
  : > "$M/told"
fi
if [ ! -e "$M/ledger" ]; then
  "$TTP" machines change add "$A" "task 1659: CPU-only reference render of base H3 with reference pictures and HyperFlow 8 steps (authors' code), seed 44, in $T: host CPUs $CPUS at nice 19, up to 190 GB of memory, about 150 GB of disk, no chip access; folder removed once its render is fetched" \
    --undo "ssh $A rm -rf $T" --expires 3d > "$M/ledger.tmp" 2>&1 || fail "the change ledger refused the entry: $(head -c 300 "$M/ledger.tmp")"
  mv "$M/ledger.tmp" "$M/ledger"; say "ledger: $(head -c 200 "$M/ledger")"
fi
if [ ! -e "$M/staged" ]; then
  ok=0
  for try in 1 2 3 4 5 6 7 8; do
    timeout 60 $SSH "$A" "mkdir -p $T" < /dev/null && timeout 1500 rsync -a --partial -e "$SSH" "$STAGE"/ "$A:$T"/ >> "$LOG" 2>&1 && { ok=1; break; }
    say "stage try $try failed"; sleep 240
  done
  [ $ok = 1 ] || fail "staging to $A:$T failed 8 times"
  : > "$M/staged"; say "staged to $A:$T"
fi

# 2. the render: start once, then watch; a yield (rc 75) waits for free looks and starts it again
noted=$(cat "$M/noted" 2> /dev/null || echo 0)
while :; do
  deadline "$D/go1659.render-deadline" "${RENDER_WAIT_S:-172800}" "the render on $A did not end in the wait (forwards kept: $noted of 8)"
  s=$(timeout 90 $SSH "$A" "bash $T/bin/status1659.sh" < /dev/null) || { say "status: ssh to $A failed"; sleep 240; continue; }
  echo "$s" > "$D/go1659.status"
  fwd=$(echo "$s" | sed -n 's/^sig: fwd=\([0-9]*\) .*/\1/p'); dn=$(echo "$s" | sed -n 's/^sig: .* done=\([01]\) .*/\1/p')
  rc=$(echo "$s" | sed -n 's/^job: *\([0-9]*\).*/\1/p'); alive=$(echo "$s" | sed -n 's/^alive: \([01]\).*/\1/p')
  [ -n "$fwd" ] || { say "status: no sig line"; sleep 240; continue; }
  # order o569 wants a progress line at least every 2 hours: between forwards, the last saved block every 100 minutes
  blk=$(echo "$s" | sed -n 's/^blk: //p' | tr -d '"{}' | cut -c1-160); now=$(date +%s)
  if [ "$dn" != 1 ] && [ $((now - $(cat "$D/go1659.beat" 2> /dev/null || echo 0))) -ge 6000 ]; then
    echo "$now" > "$D/go1659.beat"
    ev="its set-up (environment, weights) runs"; [ -z "$blk" ] || ev="last saved block: $blk"
    "$TTP" obligation progress o569 "t1659: CPU reference render (authors' code, arm hfr-fl, seed 44) on $A at $(est): $fwd of 8 forwards kept; $ev" --task 1659 > /dev/null 2>&1
    say "beat: $fwd of 8 forwards; ${blk:-set-up}"
  fi
  while [ "$noted" -lt "$fwd" ] && [ "$noted" -lt 8 ]; do
    noted=$((noted + 1)); echo $noted > "$M/noted"
    tell "ref-hfr-fl-s44-f$noted" "t1659: CPU reference render (authors' code, references + HyperFlow 8 steps, our anchored layout, seed 44) on $A: forward $noted of 8 kept at $(est)"
  done
  if [ "$dn" = 1 ]; then break; fi
  if [ "$alive" = 1 ]; then sleep 240; continue; fi
  if [ -z "$rc" ]; then
    if [ ! -e "$M/launched" ]; then launch || { say "launch: ssh failed"; sleep 120; continue; }
      : > "$M/launched"; say "launched on $A"; sleep 120; continue; fi
    # launched, not alive, no exit code yet: the set-up runs under the job shell, whose pid is written only before the render
    if echo "$s" | grep -q 'setup=0'; then sleep 240; continue; fi
    n=$(( $(cat "$D/go1659.gone" 2> /dev/null || echo 0) + 1 )); echo $n > "$D/go1659.gone"
    [ $n -ge 4 ] && fail "the job on $A is gone without an exit code (host reboot or kill)"
    sleep 240; continue
  fi
  rm -f "$D/go1659.gone"
  case $rc in
    0) sleep 60 ;;  # ended: the next look reads DONE
    75) if [ -n "${YIELD_TOLD:-}" ]; then YIELD_TOLD=; say "the yield before this chain's start was told by the chain before it"; else
        y=$(( $(cat "$M/yields" 2> /dev/null || echo 0) + 1 )); echo $y > "$M/yields"
        tell "ref-hfr-fl-s44-yield$y" "t1659: the CPU reference render on $A left after a saved state at $(est) with $fwd of 8 forwards kept (stop file: a process that is not FastH3's holds a chip, or an owner paused it); it starts again from the saved state once the host reads free twice"; fi
        while timeout 30 $SSH "$A" "[ -e $T/stop ] && [ ! -s $T/stop ]" < /dev/null; do  # an owner's pause (an empty stop file) holds until they remove it
          deadline "$D/go1659.render-deadline" "${RENDER_WAIT_S:-172800}" "an owner's stop file on $A held the render in the wait (forwards kept: $noted of 8)"; sleep 240; done
        waitfree "$A"; launch || say "relaunch: ssh failed"; say "started again on $A after yield ${y:-$(cat "$M/yields" 2> /dev/null || echo 0)}"; sleep 120 ;;
    *) fail "the job on $A ended with rc $rc" ;;
  esac
done

# 3. the fetch (frames, record, logs, final latents and the per-forward states)
# A try counts only while the box answers: the ssh route runs through tunnels on the user's Mac (coordinator's update of
# 17:36 EST 12-09), so with the route down the chain waits on a read-only reach test and writes no failed record.
ok=0; try=0; down=0
while [ $try -lt 8 ]; do
  timeout 3000 rsync -a --partial -e "$SSH" --exclude 'noise-*.pt' --exclude text-state.pt "$A:$T/ref-hfr-fl-s44/" "$F"/ >> "$LOG" 2>&1 && { ok=1; break; }
  if timeout 60 $SSH "$A" true < /dev/null 2> /dev/null; then try=$((try + 1)); down=0; say "fetch try $try failed"
  else [ $down = 1 ] || say "fetch: no route to $A: waiting until it answers (no try counted)"; down=1; fi
  sleep 240
done
[ $ok = 1 ] && [ -e "$F/DONE" ] && [ "$(ls "$F/frames" 2> /dev/null | wc -l)" = 243 ] || fail "the fetch from $A is incomplete ($(ls "$F/frames" 2> /dev/null | wc -l) frames here)"
timeout 120 $SSH "$A" "cat $T/detach/bean-ref.log" > "$F/bean-ref.log" 2> /dev/null < /dev/null
: > "$M/fetched"
tell "ref-hfr-fl-s44-fetched" "t1659: the CPU reference clip (243 frames, authors' code with references + HyperFlow 8 steps and our anchored layout, seed 44, host $A) is fetched at $(est) to $F; the read beside our hfr-fl clip is next"
exit 0
