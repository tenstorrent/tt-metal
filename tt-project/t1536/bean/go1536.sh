#!/bin/bash
# task 1536: the model-free chain of the bf16 CPU render (HyperFlow Flash, seed 42, the authors' code).
# It waits for a route to a CPU host of the machine list that reads free, reads the host free twice, tells
# the owners, records the change, stages, starts the self-ending job there, notes each kept forward and
# fetches the clip. It opens no clip, judges nothing and writes no duration or rate. Rerun it after a
# reboot: the markers in $M make each step run once and the job on the box is adopted, not started twice.
# Ends: `$M/fetched` (the clip is here), `$M/FAILED` (why, with the log's last lines) or `$M/DEADLINE`.
set -u
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1536
STAGE=$D/stage/fasth3-t1536
F=$D/ref-bf16-s42
M=$D/started
LOG=$D/go1536.log
T=/mnt/raid/smarton/fasth3-t1536
CAND=${CAND:-"yyz2-c31u02 yyz2-d30u08"}  # the two hosts left after user msg 4245 (18:06 EST 12-08); task 1542's chain tries yyz2-d30u08 first
# user msg 4245: these ten boxes go to a customer; nothing of ours starts on them, whatever CAND or a marker says
GONE="yyz2-b20u08 yyz2-c28u02 yyz2-c31u08 yyz2-d27u08 yyz2-c21u02 yyz2-d30u20 yyz2-b20u20 yyz2-d35u08 yyz2-d26u02 yyz2-c28u08"
# coordinator update of 19:15 EST 12-08: yyz2-c31u02 counts as usable for CPU-only work while Quad's row reads no for the
# tray repair: there the row is not read and a chip held by others only goes to the guard's log (CHIP_STOP=0)
NOROW=${NOROW-"yyz2-c31u02"}
CPUS=${CPUS:-16-31}; THREADS=${THREADS:-16}
norow() { case " $NOROW " in *" $1 "*) return 0 ;; esac; return 1; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$M" "$F"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
est() { TZ=America/Toronto date '+%H:%M %Z %m-%d'; }
tell() {  # $1 key, $2 text: one progress line for the task and for order o569
  "$TTP" note "$2" > /dev/null 2>&1 || "$TTP" progress report result --key "$1" "$2" > /dev/null 2>&1
  "$TTP" obligation progress o569 "$2" --task 1536 > /dev/null 2>&1
  say "told: $2"
}
fail() {  # $1 reason: the end marker a standard wake reads
  { echo "$1"; echo "--- last status"; cat "$D/go1536.status" 2> /dev/null | tail -n 34; } > "$M/FAILED.tmp"; mv "$M/FAILED.tmp" "$M/FAILED"
  say "FAILED: $1"; exit 4
}
deadline() {  # $1 file, $2 seconds, $3 what
  [ -f "$1" ] || echo $(( $(date +%s) + $2 )) > "$1"
  if [ "$(date +%s)" -ge "$(head -c 20 "$1")" ]; then echo "$3" > "$M/DEADLINE"; say "DEADLINE: $3"; exit 3; fi
}
look() {  # $1 alias: one read-only look at the host (look1536.sh)
  timeout "${LOOK_S:-90}" $SSH "$1" bash -s < "$R/tt-project/t1536/bean/look1536.sh"
}
claimed() {  # $1 alias: 0 when another task's chain here has taken this host (its host marker with no end marker beside it); the reason is left in $why
  local a=$1 f t
  for f in /home/smarton/fasth3/data/t*/started/host; do
    [ -s "$f" ] && [ "$f" != "$M/host" ] || continue
    t=${f%/host}; [ -e "$t/fetched" ] || [ -e "$t/FAILED" ] || [ -e "$t/DEADLINE" ] && continue
    [ "$(head -c 40 "$f" | tr -d ' \n')" = "$a" ] && { t=${t%/started}; why="$a: taken by task ${t##*/t} (its host marker)"; return 0; }
  done
  return 1
}
free() {  # $1 alias: 0 when every free rule holds now; the reason is left in $why
  local a=$1 l mem disk
  case " $GONE " in *" $a "*) why="$a: withdrawn (user msg 4245)"; return 1 ;; esac
  claimed "$a" && return 1
  "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$a\"" || { why="$a: not in machines.allowed"; return 1; }
  norow "$a" || { l=$(python3 -I "$R/tt-project/t1446/boxok1446.py" "$a" 2>&1 | tail -n 1 | cut -c1-200) ; case $l in ok:*) ;; *) why="$a: box rows: $l"; return 1 ;; esac; }
  l=$(look "$a") || { why="$a: no route (ssh failed)"; return 1; }
  why="$a: $l"
  echo "$l" | grep -q -- "host=[a-z0-9-]*-${a#yyz2-} " || return 1
  echo "$l" | grep -q 'raid=1 ' || return 1
  echo "$l" | grep -q 'otherref=0 ' || return 1
  echo "$l" | grep -q 'big=\[\]' || return 1
  mem=$(echo "$l" | sed -n 's/.* mem=\([0-9]*\) .*/\1/p'); disk=$(echo "$l" | sed -n 's/.* disk=\([0-9]*\) .*/\1/p')
  [ "${mem:-0}" -ge 100 ] && [ "${disk:-0}" -ge 60 ] || return 1
  "$TTP" occupancy "$a" --step test > "$D/go1536.occ" 2>&1; [ $? = 75 ] && { why="$a: occupancy held: $(head -c 160 "$D/go1536.occ")"; return 1; }
  return 0
}
if [ "${1:-}" = --probe ]; then  # the task's wake check (coordinator update of 18:26 EST 12-08): one look at each host, starts nothing
  LOOK_S=25  # the whole check stays under a minute when a host hangs
  for a in $CAND; do free "$a" && { echo "task 1536: $a reads free now: relaunch the chain to stage the render there"; exit 0; }; echo "$why" > "$D/go1536.probe.$a"; done
  echo "task 1536: waits for yyz2-c31u02 or yyz2-d30u08 to read free (memory, disk, no other task's render or claim; Quad's row too on yyz2-d30u08)"; exit 1
fi
waitfree() {  # $1 the aliases to try: two free looks in a row on one of them; the alias is left in $A
  local a n last=
  while :; do
    deadline "$D/go1536.host-deadline" "${HOST_WAIT_S:-64800}" "no CPU host of the machine list read free with a working route ($last)"
    for a in $1; do
      if free "$a"; then n=$(( $(cat "$D/go1536.free.$a" 2> /dev/null || echo 0) + 1 )); else n=0; fi
      echo $n > "$D/go1536.free.$a"
      [ "$why" != "$(cat "$D/go1536.last.$a" 2> /dev/null)" ] && { say "look: $why (free looks $n)"; echo "$why" > "$D/go1536.last.$a"; }
      last=$why
      [ $n -ge 2 ] && { A=$a; rm -f "$D"/go1536.free.*; return 0; }
    done
    sleep 150
  done
}
claim() {  # a sleeping process on $A whose command line the looks of other tasks' chains count as a render (ref1517.py), so none of them
  # takes the host between this chain's second free look and its launch; it holds nothing else and ends by itself after an hour
  timeout 60 $SSH "$A" "mkdir -p $T && cd $T && { setsid nohup bash -c ': claim of fasth3-t1536 for ref1517.py; sleep 3600; :' > /dev/null 2>&1 < /dev/null & echo \$! > claim.pid; }" < /dev/null
}
unclaim() {  # ends that process by its own pid, only while the pid is still the claim
  timeout 60 $SSH "$A" "p=\$(cat $T/claim.pid 2> /dev/null); [ -n \"\$p\" ] && grep -qa 'claim of fasth3-t1536' /proc/\$p/cmdline 2> /dev/null && { kill -- -\$p 2> /dev/null || kill \$p; }; rm -f $T/claim.pid" < /dev/null
}
launch() {  # the job shell's command line names ref1517.py from its first second, so other chains' looks see the set-up too
  timeout 60 $SSH "$A" "mkdir -p $T/detach && cd $T/detach && rm -f bean-bf16.rc && { setsid nohup bash -c ': ref1517.py of fasth3-t1536; env CPUS=$CPUS THREADS=$THREADS CHIP_STOP=$(norow "$A" && echo 0 || echo 1) bash $T/bin/job1536.sh >> bean-bf16.log 2>&1; echo \$? > bean-bf16.rc' > /dev/null 2>&1 < /dev/null & }" < /dev/null
}

[ -e "$M/fetched" ] && { say "already fetched"; exit 0; }
[ -e "$M/FAILED" ] || [ -e "$M/DEADLINE" ] && { say "an end marker is in $M: a worker reads it first"; exit 0; }
[ -s "$STAGE/MANIFEST.sha256" ] || fail "the local stage $STAGE is missing: run stage1536.sh first"

# 1. the host
if [ -s "$M/host" ]; then A=$(head -c 40 "$M/host"); else
  while :; do  # two free looks, then the claim; a tie with another task's chain goes to the other task
    waitfree "$CAND"; h=$why
    claim || { say "claim: ssh to $A failed"; sleep 150; continue; }
    sleep 30  # a look of another chain that began before the claim showed has written its host marker by now
    if claimed "$A"; then :; elif l=$(look "$A") && echo "$l" | grep -q 'otherref=0 '; then break; else why="$A: after the claim: ${l:-no route}"; fi
    say "claim on $A given back ($why)"; unclaim; sleep 150
  done
  echo "$A" > "$M/host"; echo "$CPUS" > "$M/cores"; say "host: $A, CPUs $CPUS ($h)"
fi
case " $GONE " in *" $A "*) fail "the host marker names $A, a box withdrawn by user msg 4245: move $M aside first" ;; esac
BOX=$(echo "$A" | sed 's/^yyz2-/bh-glx-803-/')
if [ ! -e "$M/told" ]; then
  txt="FYI, no action needed: FastH3 task 1536 starts one host-CPU-only render on $A ($BOX) at $(est): the authors' HyperFlow Flash code in bf16, one 4 s clip, $THREADS threads on CPUs $CPUS at nice 19, up to 100 GB of memory, no chip access and no reset, files only under $T. It ends by itself and its folder is removed after the fetch. To pause it between two forwards: touch $T/stop. $(norow "$A" && echo "It leaves CPUs 0-15 and 32-63 alone." || echo "It also writes that stop file itself when a process that is not FastH3's holds a chip.") Tell FastH3 if it is in your way. [Authored by AI]"
  for p in Quad tt-buddy sulphur; do "$TTP" note --to "$p" "$txt" >> "$LOG" 2>&1 || say "note to $p not filed (rc $?)"; done
  : > "$M/told"
fi
if [ ! -e "$M/ledger" ]; then
  "$TTP" machines change add "$A" "task 1536: CPU-only bf16 reference render of HyperFlow Flash (authors' code), seed 42, in $T: host CPUs $CPUS at nice 19, no chip access; folder removed once its render is fetched" \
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
  deadline "$D/go1536.render-deadline" "${RENDER_WAIT_S:-108000}" "the render on $A did not end in the wait (forwards kept: $noted of 6)"
  s=$(timeout 90 $SSH "$A" "bash $T/bin/status1536.sh" < /dev/null) || { say "status: ssh to $A failed"; sleep 240; continue; }
  echo "$s" > "$D/go1536.status"
  fwd=$(echo "$s" | sed -n 's/^sig: fwd=\([0-9]*\) .*/\1/p'); dn=$(echo "$s" | sed -n 's/^sig: .* done=\([01]\) .*/\1/p')
  rc=$(echo "$s" | sed -n 's/^job: *\([0-9]*\).*/\1/p'); alive=$(echo "$s" | sed -n 's/^alive: \([01]\).*/\1/p')
  [ -n "$fwd" ] || { say "status: no sig line"; sleep 240; continue; }
  while [ "$noted" -lt "$fwd" ] && [ "$noted" -lt 6 ]; do
    noted=$((noted + 1)); echo $noted > "$M/noted"
    if [ $noted = 1 ]; then how=$(echo "$s" | grep -aE 'forward 1: read back|forward00\.pt is on disk but' | tail -n 1)
      case $how in
        *'read back'*) tell "flash-bf16-s42-f1" "t1536: bf16 CPU render of Flash seed 42 on $A started at $(est): forward 1 of 6 is read back from task 1517's forward of blx04 (its input equals the loop's)" ;;
        *'computed again'*) tell "flash-bf16-s42-f1" "t1536: bf16 CPU render of Flash seed 42 on $A started at $(est): task 1517's forward of blx04 did not match the loop's input here, so forward 1 of 6 is computed again on $A" ;;
        *) noted=0; echo 0 > "$M/noted"; break ;;  # the rig has not reached it yet: the next look notes it
      esac
    else tell "flash-bf16-s42-f$noted" "t1536: bf16 CPU render of Flash seed 42 on $A: forward $noted of 6 kept at $(est)"; fi
  done
  if [ "$dn" = 1 ]; then break; fi
  if [ "$alive" = 1 ]; then sleep 240; continue; fi
  if [ -z "$rc" ]; then
    if [ ! -e "$M/launched" ]; then launch || { say "launch: ssh failed"; sleep 120; continue; }
      : > "$M/launched"; say "launched on $A"
      tell "flash-bf16-s42-launch" "FIRST: render on $A since $(est), cores $CPUS ($THREADS threads, nice 19; weka's CPUs 1, 2, 33, 34 and CPUs 0, 3-15, 32, 35-63 left alone), ETA $(TZ=America/Toronto date -d '+270 min' '+%H:%M %Z %m-%d') (set-up first: its venv and the weights go into $T; then forwards 2 to 6 of the bf16 clip and the decode)"
      unclaim || say "unclaim: ssh failed (the claim ends by itself)"; sleep 120; continue; fi
    # launched, not alive, no exit code yet: the set-up runs under the job shell, whose pid is written only before the render
    if echo "$s" | grep -q 'setup=0'; then sleep 240; continue; fi
    n=$(( $(cat "$D/go1536.gone" 2> /dev/null || echo 0) + 1 )); echo $n > "$D/go1536.gone"
    [ $n -ge 4 ] && fail "the job on $A is gone without an exit code (host reboot or kill)"
    sleep 240; continue
  fi
  rm -f "$D/go1536.gone"
  case $rc in
    0) sleep 60 ;;  # ended: the next look reads DONE
    75) y=$(( $(cat "$M/yields" 2> /dev/null || echo 0) + 1 )); echo $y > "$M/yields"
        tell "flash-bf16-s42-yield$y" "t1536: the bf16 CPU render on $A left between two forwards at $(est) with $fwd of 6 kept (stop file: a process that is not FastH3's holds a chip, or an owner paused it); it starts again from the kept forwards once the host reads free twice"
        while timeout 30 $SSH "$A" "[ -e $T/stop ] && [ ! -s $T/stop ]" < /dev/null; do  # an owner's pause (an empty stop file) holds until they remove it
          deadline "$D/go1536.render-deadline" "${RENDER_WAIT_S:-108000}" "an owner's stop file on $A held the render in the wait (forwards kept: $noted of 6)"; sleep 240; done
        waitfree "$A"; launch || say "relaunch: ssh failed"; say "started again on $A after yield $y"; sleep 120 ;;
    *) fail "the job on $A ended with rc $rc" ;;
  esac
done

# 3. the fetch (frames, record, logs, final latents and the per-forward states)
ok=0
for try in 1 2 3 4 5 6 7 8; do
  timeout 3000 rsync -a --partial -e "$SSH" --exclude 'noise-*.pt' --exclude text-state.pt "$A:$T/ref-bf16-s42/" "$F"/ >> "$LOG" 2>&1 && { ok=1; break; }
  say "fetch try $try failed"; sleep 240
done
[ $ok = 1 ] && [ -e "$F/DONE" ] && [ "$(ls "$F/frames" 2> /dev/null | wc -l)" = 107 ] || fail "the fetch from $A is incomplete ($(ls "$F/frames" 2> /dev/null | wc -l) frames here)"
timeout 120 $SSH "$A" "cat $T/detach/bean-bf16.log" > "$F/bean-bf16.log" 2> /dev/null < /dev/null
: > "$M/fetched"
tell "flash-bf16-s42-fetched" "t1536: the bf16 CPU clip of Flash seed 42 (107 frames, authors' code, host $A) is fetched at $(est) to $F; the read against RULE.txt is next"
exit 0
