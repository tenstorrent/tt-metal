#!/bin/bash
# task 1446: seed 43 of the HyperFlow Flash CPU reference on yyz2-b20u20, once task 1436's render has left that box
# (coordinator update of 11:05 PST 12-07: after the note `ROWS olderos wind-down 1436`, or when the box shows no render
# process and no /home/smarton/fasth3-ref1436). Files go under /mnt/raid/smarton/fasth3-ref1446 (user message id 3804:
# not on the disk with the least space). Model-free; safe to rerun: each step done is a file in s43.started/.
#   ttp detach go43 --resumable --idle-ok "..." -- bash tt-project/t1446/bean/go43.sh
set -u
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1446
A=yyz2-b20u20; SEED=43; T=/mnt/raid/smarton/fasth3-ref1446; CPUS=4-31; THREADS=28
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; LOG=$D/go43.log; M=$D/s43.started
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
mkdir -p "$D"
[ -f "$D/go43.deadline" ] || echo $(( $(date +%s) + ${WAIT_S:-21600} )) > "$D/go43.deadline"
DEADLINE=$(head -c 20 "$D/go43.deadline")
look() {  # one read-only look at the box: big=[pid:name ...] of processes over 6 GB that are not weka's, ref1436=0|1, raid=0|1
  timeout 60 $SSH "$A" 'big=$(ps -eo pid=,rss=,comm= | awk "\$2 > 6000000 && \$3 !~ /^weka/ { printf \"%s:%s \", \$1, \$3 }")
    f=0; [ -e /home/smarton/fasth3-ref1436 ] && f=1; r=0; [ -d /mnt/raid/smarton ] && [ -w /mnt/raid/smarton ] && mountpoint -q /mnt/raid && r=1
    echo "big=[$big] ref1436=$f raid=$r"' < /dev/null
}
if [ ! -e "$M/launched" ]; then
  free=0; last=
  while :; do
    if [ -d "$M" ] && [ ! -e "$M/owner-go43" ]; then say "seed 43 was started elsewhere ($M exists): nothing to do"; exit 0; fi
    [ -e "$M/owner-go43" ] && break  # a rerun after the start marker: go on with the steps left
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      say "deadline: $A did not come free ($last)"
      "$TTP" note "t1446: seed 43 has not started at $(pst): yyz2-b20u20 did not come free in the wait ($last). The next run of task 1446 places it (on the box of seed 44 or 42 after its render, or on yyz2-d35u02 after Quad's end note)." > /dev/null 2>&1
      exit 3
    fi
    wind=0; grep -l -s 'ROWS olderos wind-down' "$R"/tt-project/state/runs/5[2-9][0-9][0-9]/progress.md > /dev/null 2>&1 && wind=1
    l=$(look) || { free=0; last="ssh to $A failed"; sleep 240; continue; }
    last="$l wind-down-note=$wind"
    ok=1
    echo "$l" | grep -q 'big=\[\]' || ok=0
    echo "$l" | grep -q 'raid=1' || ok=0
    { echo "$l" | grep -q 'ref1436=0' || [ $wind = 1 ]; } || ok=0
    "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$A\"" || { ok=0; last="$last not-in-machines.allowed"; }
    if [ $ok = 1 ]; then free=$((free + 1)); else free=0; fi
    [ "$last" != "$(cat "$D/go43.last" 2> /dev/null)" ] && { say "look: $last (free looks $free)"; echo "$last" > "$D/go43.last"; }
    if [ $free -ge 2 ]; then
      "$TTP" occupancy "$A" --step test > "$D/go43.occ" 2>&1; orc=$?
      if [ $orc = 75 ]; then say "occupancy: held (rc 75): $(head -c 300 "$D/go43.occ")"; free=0; sleep 120; continue; fi
      mkdir "$M" 2> /dev/null || { say "seed 43 was started elsewhere ($M exists): nothing to do"; exit 0; }
      : > "$M/owner-go43"; say "$A is free ($last; occupancy rc $orc): starting seed 43"
      break
    fi
    sleep 150
  done
  if [ ! -e "$M/quad" ]; then
    "$TTP" note --to Quad "FYI, no action needed: FastH3 task 1446 starts one host-CPU-only render on yyz2-b20u20 (bh-glx-803-b20u20) at $(pst), in the place task 1436's render just left: HyperFlow Flash reference in float32, about 2.5 to 3 h, $THREADS threads on CPUs $CPUS (off the weka cores 1 and 2, cores 0-3 left free), up to about 130 GB of memory, files only under $T. No chip access, no reset, no setting changed. It leaves at its next saved forward when a process opens the chips there three looks in a row; ask and it leaves at once. [Authored by AI]" >> "$LOG" 2>&1
    : > "$M/quad"
  fi
  if [ ! -e "$M/change" ]; then
    "$TTP" machines change add "$A" "task 1446: CPU-only reference render of HyperFlow Flash (authors' code, float32), seed 43, in $T (the raid, not the root disk): host CPUs $CPUS, no chip access; folder removed once its render is fetched" --undo "ssh $A rm -rf $T" --expires 3d >> "$LOG" 2>&1 || { say "the change entry was refused: not starting"; exit 4; }
    : > "$M/change"
  fi
  if [ ! -e "$M/staged" ]; then
    "$E/bean/stage1446.sh" "$A" "$SEED" "$T" >> "$LOG" 2>&1 || { say "staging failed: $(tail -n 3 "$LOG" | tr '\n' '|' | cut -c1-400)"; "$TTP" note "t1446: staging seed 43 on $A failed at $(pst): $(tail -n 3 "$LOG" | tr '\n' '|' | cut -c1-400)" > /dev/null 2>&1; exit 5; }
    : > "$M/staged"
  fi
  l=$(look) || l=
  echo "$l" | grep -q 'big=\[\]' || { say "a big process appeared on $A before the start ($l): not starting"; "$TTP" note "t1446: seed 43 not started on $A at $(pst): a big process appeared after staging ($l). The next run of task 1446 decides." > /dev/null 2>&1; exit 6; }
  "$TTP" detach --remote "$A" --dir "$T/detach" bean-s$SEED -- env CPUS=$CPUS THREADS=$THREADS bash "$T/bin/job1446.sh" "$SEED" >> "$LOG" 2>&1 || {
    say "ttp detach --remote refused ($(tail -n 2 "$LOG" | tr '\n' '|' | cut -c1-300)): starting the same job with setsid nohup, same files"
    timeout 60 $SSH "$A" "mkdir -p $T/detach && cd $T/detach && test ! -e bean-s$SEED.log && { setsid nohup bash -c 'env CPUS=$CPUS THREADS=$THREADS bash $T/bin/job1446.sh $SEED > bean-s$SEED.log 2>&1; echo \$? > bean-s$SEED.rc' > /dev/null 2>&1 < /dev/null & } && echo started" < /dev/null >> "$LOG" 2>&1
  } || { say "the remote start failed: $(tail -n 3 "$LOG" | tr '\n' '|' | cut -c1-400)"; "$TTP" note "t1446: the start of seed 43 on $A failed at $(pst): $(tail -n 3 "$LOG" | tr '\n' '|' | cut -c1-400)" > /dev/null 2>&1; exit 7; }
  : > "$M/launched"
  "$TTP" note "task #1446: seed 43 started on $A at $(pst) (job bean-s43 under $T on the box's raid, CPUs $CPUS, $THREADS threads; Quad told first; box change entry added). It builds its environment and fetches the public files without a token first (sha256-checked), then renders; the RATE note follows forward 1." > /dev/null 2>&1
  say "launched bean-s$SEED on $A"
fi
THREADS=$THREADS CPUS=$CPUS exec bash "$E/bean/watch1446.sh" "$A" "$SEED" "$T"
