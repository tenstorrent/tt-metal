#!/bin/bash
# gobf16.sh: the one chain of task 1659's bf16 forward 1 of arm lxr-fl (authors' code, CPU only) on yyz2-c21u08, run on the
# project host under `ttp detach`. It waits for the host to read free (Quad's test window over, then two free looks),
# stages, starts jobbf16.sh there, watches it, starts it again from its saved state after a yield or a host reboot, and
# fetches forward 1. It starts no device job and opens no chip. Markers in $M make a restart of this chain repeat nothing.
# Exits: 0 fetched (or an end marker is there), 3 a wait's deadline (marker DEADLINE), 4 failed (marker FAILED).
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1659; B=$R/tt-project/t1659/bf16
STAGE=$D/stage/fasth3-bf16; F=$D/bf16-lxr-fl-s44; M=$D/bf16-started; LOG=$D/gobf16.log
A=yyz2-c21u08; BOX=bh-glx-803-c21u08; T=/mnt/raid/smarton/fasth3-c21u08/cpubf16
MEM_GB=${MEM_GB:-200}; DISK_GB=${DISK_GB:-20}; CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}
# Quad holds the host for a tray test for about 4 hours from 13:00 EST 12-09 (its note 2acc6f239058ab01), and the coordinator's
# word (13:12 EST) is: start again "once I say the box is back". That word is the file $BACK (a wake of task 1659 or the
# coordinator writes it): with it, two free looks 3 minutes apart start the job. Without it nothing starts before 18:00 EST
# (the window's end plus an hour), and then only after 30 minutes of unbroken free looks (no chip holder that is not ours).
BACK=$D/box-back-$A
NOT_BEFORE=${NOT_BEFORE:-$(date -d '2026-12-09T23:00:00Z' +%s)}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$M" "$F"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
est() { TZ=America/Toronto date '+%H:%M %Z %m-%d'; }
tell() { "$TTP" note "$2" > /dev/null 2>&1 || "$TTP" progress report result --key "$1" "$2" > /dev/null 2>&1
  "$TTP" obligation progress o569 "$2" --task 1659 > /dev/null 2>&1; say "told: $2"; }
fail() { { echo "$1"; echo "--- last status"; tail -n 34 "$D/gobf16.status" 2> /dev/null; } > "$M/FAILED.tmp"; mv "$M/FAILED.tmp" "$M/FAILED"; say "FAILED: $1"; exit 4; }
deadline() { [ -f "$1" ] || echo $(( $(date +%s) + $2 )) > "$1"
  if [ "$(date +%s)" -ge "$(head -c 20 "$1")" ]; then echo "$3" > "$M/DEADLINE"; say "DEADLINE: $3"; exit 3; fi; }
look() { timeout 90 $SSH "$A" bash -s < "$B/lookbf16.sh"; }
free() {  # 0 when every free rule holds now (the rules of go1659.sh, with this job's memory and disk); the reason is left in $why
  local l row mem disk
  UPD=
  "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$A\"" || { why="$A: not in machines.allowed"; return 1; }
  l=$(python3 -I "$R/tt-project/t1446/boxok1446.py" "$A" 2>&1 | tail -n 1)
  UPD=$(echo "$l" | sed -n 's/.*tsv \[[^]]*updated=\([^];]*\).*/\1/p'); row=$(echo "$l" | cut -c1-200)
  l=$(look) || { why="$A: no route (ssh failed)"; return 1; }
  why="$A: $l"
  # the coordinator's rule for this host (00:45 EST 12-09): Quad's row free, or no soak of theirs runs and no process outside FastH3's folders holds a chip
  case $row in ok:*) ;; *)
    if echo "$l" | grep -q 'soak=0 chip=0 '; then UPD="look $(date +%s)"; else why="$A: box rows: $row | $l"; return 1; fi ;;
  esac
  [ "$(echo "$l" | sed -n 's/.* load=\([0-9]*\) .*/\1/p')" -le $(( $(echo "$l" | sed -n 's/.* cpus=\([0-9]*\) .*/\1/p') / 2 )) ] || { why="$why (load)"; return 1; }
  echo "$l" | grep -q -- "host=$BOX " || { why="$why (host name)"; return 1; }
  echo "$l" | grep -q 'raid=1 ' || { why="$why (raid)"; return 1; }
  echo "$l" | grep -q 'otherref=0 ' || { why="$why (another render)"; return 1; }
  echo "$l" | grep -q 'big=\[\]' || { why="$why (a big process)"; return 1; }
  mem=$(echo "$l" | sed -n 's/.* mem=\([0-9]*\) .*/\1/p'); disk=$(echo "$l" | sed -n 's/.* disk=\([0-9]*\) .*/\1/p')
  [ "${mem:-0}" -ge "$MEM_GB" ] && [ "${disk:-0}" -ge "$DISK_GB" ] || { why="$why (memory or disk)"; return 1; }
  "$TTP" occupancy "$A" --step test > "$D/gobf16.occ" 2>&1; [ $? = 75 ] && { why="$A: occupancy held: $(head -c 160 "$D/gobf16.occ")"; return 1; }
  return 0
}
waitfree() {  # returns after two free looks in a row, at least 3 minutes apart and from two writes of Quad's row (or two looks of ours)
  local n f1 now gap last=
  while [ ! -e "$BACK" ] && [ "$(date +%s)" -lt "$NOT_BEFORE" ]; do sleep 120; done
  while :; do
    deadline "$D/gobf16.host-deadline" "${HOST_WAIT_S:-129600}" "$A did not read free in the wait ($last)"
    gap=${LOOK_GAP_S:-180}; [ -e "$BACK" ] || gap=${QUIET_S:-1800}
    if free; then
      f1=$(grep -s '|' "$D/gobf16.free" | head -n 1); now=$(date +%s); n=1
      if [ -z "$f1" ]; then echo "$now|$UPD" > "$D/gobf16.free"
      elif [ "${f1#*|}" != "$UPD" ] && [ $((now - ${f1%%|*})) -ge $gap ]; then n=2; fi
    else n=0; rm -f "$D/gobf16.free"; fi
    [ "$why" != "$(cat "$D/gobf16.last" 2> /dev/null)" ] && { say "look: $why (free looks $n; Quad's row written ${UPD:-?})"; echo "$why" > "$D/gobf16.last"; }
    last=$why
    [ $n -ge 2 ] && { rm -f "$D/gobf16.free" "$D/gobf16.host-deadline"; return 0; }
    sleep 95
  done
}
launch() {
  timeout 60 $SSH "$A" "mkdir -p $T/detach && cd $T/detach && rm -f bf16.rc && { setsid nohup bash -c 'env CPUS=$CPUS THREADS=$THREADS NEED_GB=$MEM_GB bash $T/bin/jobbf16.sh bf16ref1542.py >> bf16.log 2>&1; echo \$? > bf16.rc' > /dev/null 2>&1 < /dev/null & }" < /dev/null
}
before_start() {  # once the host reads free: the note to Quad, the ledger entry, the stage
  if [ ! -e "$M/told" ]; then
    txt="FYI, no action needed: FastH3 task 1659 starts one host-CPU-only job on $A ($BOX) at $(est): the authors' H3 reference-pictures code, one forward with bf16 weights, about 2 hours, $THREADS threads pinned to CPUs $CPUS at nice 19, up to $MEM_GB GB of memory, 3 GB of disk in $T, no chip access. It leaves after a saved state when a process that is not FastH3's holds a chip for 90 s, or at once when you run: touch $T/stop. Task 1659's HyperFlow render there (our earlier note) starts again only after this job ends, never both at once. [Authored by AI]"
    "$TTP" note --to Quad "$txt" >> "$LOG" 2>&1 || say "note to Quad not filed (rc $?)"
    : > "$M/told"
  fi
  if [ ! -e "$M/ledger" ]; then
    "$TTP" machines change add "$A" "task 1659: CPU-only bf16 forward 1 of arm lxr-fl (authors' code) in $T: host CPUs $CPUS at nice 19, up to $MEM_GB GB of memory, about 3 GB of disk, no chip access; it reads the environment and model files of $T/../cpu1659 (ledger entry 8728)" \
      --undo "ssh $A rm -rf $T" --expires 3d > "$M/ledger.tmp" 2>&1 || fail "the change ledger refused the entry: $(head -c 300 "$M/ledger.tmp")"
    mv "$M/ledger.tmp" "$M/ledger"; say "ledger: $(head -c 200 "$M/ledger")"
  fi
  if [ ! -e "$M/staged" ]; then
    local ok=0 try
    for try in 1 2 3 4 5 6; do
      timeout 60 $SSH "$A" "mkdir -p $T" < /dev/null && timeout 1200 rsync -aL --partial --rsync-path="nice -n 19 rsync" -e "$SSH" "$STAGE"/ "$A:$T"/ >> "$LOG" 2>&1 && { ok=1; break; }
      say "stage try $try failed"; sleep 120
    done
    [ $ok = 1 ] || fail "staging to $A:$T failed 6 times"
    : > "$M/staged"; say "staged to $A:$T"
  fi
}

[ -e "$M/fetched" ] && { say "already fetched"; exit 0; }
[ -e "$M/FAILED" ] || [ -e "$M/DEADLINE" ] && { say "an end marker is in $M: a worker reads it first"; exit 0; }
[ -s "$STAGE/MANIFEST.sha256" ] || fail "the local stage $STAGE is missing: run stagebf16.sh first"
say "chain start: waits for $A (the file $BACK, or $(TZ=America/Toronto date -d "@$NOT_BEFORE" '+%H:%M %Z %m-%d') and 30 minutes of free looks)"
if [ ! -e "$M/staged" ]; then waitfree; before_start; fi

gone=0; zero=0
while :; do
  deadline "$D/gobf16.run-deadline" "${RUN_WAIT_S:-172800}" "the bf16 forward on $A did not end in the wait"
  s=$(timeout 90 $SSH "$A" "bash $T/bin/statusbf16.sh" < /dev/null) || { say "status: ssh to $A failed"; sleep 120; continue; }
  echo "$s" > "$D/gobf16.status"
  dn=$(echo "$s" | sed -n 's/^sig: .* done=\([01]\) .*/\1/p'); rc=$(echo "$s" | sed -n 's/^job: *\([0-9]*\).*/\1/p'); alive=$(echo "$s" | sed -n 's/^alive: \([01]\).*/\1/p')
  [ -n "$dn" ] || { say "status: no sig line"; sleep 120; continue; }
  [ "$dn" = 1 ] && break
  blk=$(echo "$s" | sed -n 's/^blk: //p' | tr -d '"{}' | cut -c1-160); now=$(date +%s)
  if [ "$alive" = 1 ]; then
    gone=0
    if [ $((now - $(cat "$D/gobf16.beat" 2> /dev/null || echo 0))) -ge 6000 ]; then
      echo "$now" > "$D/gobf16.beat"
      "$TTP" obligation progress o569 "t1659: bf16 forward 1 of arm lxr-fl (authors' code, CPU) runs on $A at $(est); ${blk:+last saved block: $blk}" --task 1659 > /dev/null 2>&1
      say "beat: ${blk:-set-up}"
    fi
    sleep 120; continue
  fi
  if [ -e "$M/launched" ] && [ -z "$rc" ]; then  # started, not alive, no exit code: a host reboot or a kill
    gone=$((gone + 1)); [ $gone -lt 3 ] && { sleep 60; continue; }
    say "the job on $A is gone without an exit code (host reboot or kill): it starts again from its saved state"
  fi
  case ${rc:-none} in
    0) zero=$((zero + 1)); [ $zero -ge 5 ] && fail "the job on $A ended with rc 0 and no DONE file"; sleep 30; continue ;;
    75) y=$(( $(cat "$M/yields" 2> /dev/null || echo 0) + 1 )); echo $y > "$M/yields"
        tell "bf16-lxr-fl-yield$y" "t1659: the bf16 forward on $A left after a saved state at $(est) (stop file: a process that is not FastH3's holds a chip, the HyperFlow render runs, or an owner paused it); it starts again from the saved block once the host reads free twice"
        while timeout 30 $SSH "$A" "[ -e $T/stop ] && [ ! -s $T/stop ]" < /dev/null; do
          deadline "$D/gobf16.run-deadline" "${RUN_WAIT_S:-172800}" "an owner's stop file on $A held the bf16 forward in the wait"; sleep 240; done ;;
    76|none) ;;
    *) fail "the bf16 job on $A ended with rc $rc" ;;
  esac
  n=$(( $(cat "$M/launches" 2> /dev/null || echo 0) + 1 ))
  [ $n -le 12 ] || fail "12 starts on $A without a kept forward"
  [ -e "$M/launched" ] && waitfree
  launch || { say "launch: ssh failed"; sleep 120; continue; }
  echo $n > "$M/launches"; : > "$M/launched"; gone=0; say "launched on $A (start $n)"
  [ $n = 1 ] && tell "bf16-lxr-fl-start" "t1659: bf16 forward 1 of arm lxr-fl (authors' code with their own bf16 transformer mode, CPU only, seed 44) started on $A at $(est); about 2 hours"
  sleep 120
done

ok=0
for try in 1 2 3 4 5 6; do
  timeout 1500 rsync -a --partial -e "$SSH" --exclude 'noise-*.pt' --exclude text-state.pt --exclude block-ckpt.pt "$A:$T/bf16-lxr-fl-s44/" "$F"/ >> "$LOG" 2>&1 && { ok=1; break; }
  say "fetch try $try failed"; sleep 120
done
[ $ok = 1 ] && [ -e "$F/DONE" ] && [ -s "$F/forward00.pt" ] || fail "the fetch from $A is incomplete"
timeout 120 $SSH "$A" "cat $T/detach/bf16.log" > "$F/bf16.log" 2> /dev/null < /dev/null
: > "$M/fetched"
tell "bf16-lxr-fl-fetched" "t1659: bf16 forward 1 of arm lxr-fl (authors' code, CPU, seed 44, host $A) is fetched at $(est) to $F; its row against the fp32 reference (device: 0.7363) is next"
exit 0
