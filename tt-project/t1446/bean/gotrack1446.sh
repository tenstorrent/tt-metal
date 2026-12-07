#!/bin/bash
# task 1446: the 124-frame references of task 1445's tracking shot from text (seed 44, 6 forwards) with the authors' code
# on host CPUs (coordinator updates of 13:00 and 13:25 PST 12-07). One copy runs per box (yyz2-c28u02, yyz2-b20u20). It
# waits until the box's 4 s render has ended and its clip is on blx04, then takes the full-size render (1344x768, like
# for like with the device clip) if no box has it yet, else the half-size early read (672x384, not like for like).
# Files only under /mnt/raid/smarton/fasth3-ref1446. Model-free; safe to rerun: each step done is a file in s<TAG>.started/.
#   ttp detach gotrack-<box> --step none --resumable --idle-ok "..." -- bash tt-project/t1446/bean/gotrack1446.sh ALIAS
set -u
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1446
A=${1:?ssh alias}; T=/mnt/raid/smarton/fasth3-ref1446; CPUS=4-31; THREADS=28
case $A in
  yyz2-c28u02) S4=42; OLD=/home/smarton/fasth3-ref1446 ;;
  yyz2-b20u20) S4=43; OLD= ;;
  *) echo "gotrack1446.sh: $A is not a box of this step"; exit 2 ;;
esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; LOG=$D/gotrack-$A.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
tl() { tail -n 3 "$LOG" | tr '\n' '|' | cut -c1-400; }
mkdir -p "$D"
[ -f "$D/gotrack-$A.deadline" ] || echo $(( $(date +%s) + ${WAIT_S:-14400} )) > "$D/gotrack-$A.deadline"
DEADLINE=$(head -c 20 "$D/gotrack-$A.deadline")
look() {  # one read-only look at the box: processes over 6 GB that are not weka's, the raid, its free space
  timeout 60 $SSH "$A" 'big=$(ps -eo pid=,rss=,comm= | awk "\$2 > 6000000 && \$3 !~ /^weka/ { printf \"%s:%s \", \$1, \$3 }")
    r=0; [ -d /mnt/raid/smarton ] && [ -w /mnt/raid/smarton ] && mountpoint -q /mnt/raid && r=1
    echo "big=[$big] raid=$r raidfree=$(df -BG --output=avail /mnt/raid 2> /dev/null | tail -n 1 | tr -dc 0-9)G"' < /dev/null
}
TAG=; for tg in 44-124f-track 44-124f-trackhalf; do [ -e "$D/s$tg.started/owner-$A" ] && TAG=$tg; done
okline=
if [ -z "$TAG" ]; then
  free=0; last=
  while :; do
    if [ -d "$D/s44-124f-track.started" ] && [ -d "$D/s44-124f-trackhalf.started" ]; then say "both tracking-shot renders were started elsewhere: nothing to do"; exit 0; fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      say "deadline: $A did not come free ($last)"
      "$TTP" note "t1446: no tracking-shot render has started on $A at $(pst): the box did not come free in the wait ($(echo "$last" | cut -c1-500)). The next run of task 1446 places it." > /dev/null 2>&1
      exit 3
    fi
    safe=0; [ -e "$D/boxfree-$A.posted" ] && safe=1
    [ $safe = 0 ] && [ -f "$D/post-$A-s$S4/DONE" ] && [ -s "$D/post-$A-s$S4/ref-s$S4.mp4" ] && safe=1
    if [ $safe = 0 ]; then
      now="the 4 s clip of seed $S4 is not on blx04 yet"; [ "$now" != "$last" ] && say "$now"; last=$now; free=0; sleep 120; continue
    fi
    l=$(look) || { free=0; last="ssh to $A failed"; sleep 120; continue; }
    okline=$(python3 -I "$E/boxok1446.py" "$A" 2>&1 | head -c 900); brc=${PIPESTATUS[0]}
    now="$l | $okline"; ok=1
    echo "$l" | grep -q 'big=\[\]' || ok=0
    echo "$l" | grep -q 'raid=1' || ok=0
    [ "$brc" = 0 ] || ok=0
    "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$A\"" || { ok=0; now="$now not-in-machines.allowed"; }
    if [ $ok = 1 ]; then free=$((free + 1)); else free=0; fi
    [ "$now" != "$last" ] && say "look: $now (free looks $free)"; last=$now
    if [ $free -ge 2 ]; then
      "$TTP" occupancy "$A" --step test > "$D/gotrack-$A.occ" 2>&1; orc=$?
      if [ $orc = 75 ]; then say "occupancy: held (rc 75): $(head -c 300 "$D/gotrack-$A.occ")"; free=0; sleep 120; continue; fi
      for tg in 44-124f-track 44-124f-trackhalf; do
        if mkdir "$D/s$tg.started" 2> /dev/null; then : > "$D/s$tg.started/owner-$A"; TAG=$tg; break; fi
      done
      [ -n "$TAG" ] || { say "both tracking-shot renders were started elsewhere: nothing to do"; exit 0; }
      say "$A is free (occupancy rc $orc): it takes $TAG"
      break
    fi
    sleep 60
  done
fi
M=$D/s$TAG.started
case $TAG in
  *-track) SIZE=1344x768; RT="124f track"; LBL="like for like with task 1445's device clip"; DUR="about 3 to 3.5 h"; MEM=180 ;;
  *) SIZE=672x384; RT="124f track half"; LBL="the early read at about half size, not like for like"; DUR="under about 1 h"; MEM=80 ;;
esac
WHATX="authors' code (Video-Rebirth/hyperflow-h3-flash dc67ea77de77, weights fl2va_bf16) on host CPU, float32, dense attention, HyperFlow Flash 6 forwards, 124 frames $SIZE, task 1445's tracking shot from text alone, seed 44 ($LBL)"
if [ ! -e "$M/launched" ]; then
  [ -n "$okline" ] || okline=$(python3 -I "$E/boxok1446.py" "$A" 2>&1 | head -c 900)
  if [ ! -e "$M/quad" ]; then
    "$TTP" note --to Quad "FYI, no action needed: FastH3 task 1446 starts one host-CPU-only render on $A at $(pst), now that its 4 s render there has ended: HyperFlow Flash reference, 124 frames $SIZE, $DUR (an estimate), $THREADS threads on CPUs $CPUS (off the weka cores 1 and 2, cores 0-3 left free), up to about $MEM GB of memory, files only under $T (not /mnt/raid/nof, not on /). No chip access, no reset, no setting changed, no token on the box. It keeps its state after each forward and leaves at once when asked. Your status rows as read before the start: $(echo "$okline" | cut -c1-700). A note follows when it ends. [Authored by AI]" >> "$LOG" 2>&1
    : > "$M/quad"
  fi
  if [ ! -e "$M/change" ]; then
    "$TTP" machines change add "$A" "task 1446: CPU-only reference render of HyperFlow Flash (authors' code, float32), 124-frame tracking shot $SIZE seed 44, in $T (the raid, not the root disk): host CPUs $CPUS, no chip access; folder removed once its render is fetched" --undo "ssh $A rm -rf $T" --expires 3d >> "$LOG" 2>&1 || { say "the change entry was refused: not starting"; exit 4; }
    : > "$M/change"
  fi
  if [ ! -e "$M/prep" ]; then  # lsblk and df before anything is placed; a box whose model files sit in the home folder gets them copied to the raid
    timeout 1700 $SSH "$A" "lsblk -o NAME,SIZE,TYPE,MOUNTPOINT | grep -v loop | head -n 24; df -h / /mnt/raid | tail -n 2; mountpoint -q /mnt/raid || exit 9; mkdir -p $T || exit 9
      if [ -n '$OLD' ] && [ ! -e $T/setup.ok ]; then for x in venv venv.ok dl-minimax-h3 dl-flash; do
        if [ -e $OLD/\$x ] && [ ! -e $T/\$x ]; then rm -rf $T/.tmp-\$x; nice -n 19 cp -a $OLD/\$x $T/.tmp-\$x && mv $T/.tmp-\$x $T/\$x || exit 8; fi; done; fi
      echo \"prep: \$(du -sh $T | cut -f1) in $T\"" < /dev/null >> "$LOG" 2>&1 || { say "the prep on $A failed: $(tl)"; "$TTP" note "t1446: the prep of $TAG on $A failed at $(pst): $(tl)" > /dev/null 2>&1; exit 5; }
    : > "$M/prep"
  fi
  if [ ! -e "$M/staged" ]; then
    "$E/bean/stagetrack1446.sh" "$A" "$TAG" "$T" >> "$LOG" 2>&1 || { say "staging failed: $(tl)"; "$TTP" note "t1446: staging $TAG on $A failed at $(pst): $(tl)" > /dev/null 2>&1; exit 5; }
    : > "$M/staged"
  fi
  cmp=$(python3 -I "$E/noisecmp1446.py" "$TAG" 2>&1 | head -c 500); crc=${PIPESTATUS[0]}
  say "noise compare (rc $crc): $cmp"
  l=$(look) || l=
  echo "$l" | grep -q 'big=\[\]' || { say "a big process appeared on $A before the start ($l): not starting"; "$TTP" note "t1446: $TAG not started on $A at $(pst): a big process appeared after staging ($l). The next run of task 1446 decides." > /dev/null 2>&1; exit 6; }
  "$TTP" detach --remote "$A" --dir "$T/detach" bean-s$TAG -- env CPUS=$CPUS THREADS=$THREADS bash "$T/bin/job1446.sh" "$TAG" >> "$LOG" 2>&1 || {
    say "ttp detach --remote refused ($(tail -n 2 "$LOG" | tr '\n' '|' | cut -c1-300)): starting the same job with setsid nohup, same files"
    timeout 60 $SSH "$A" "mkdir -p $T/detach && cd $T/detach && test ! -e bean-s$TAG.log && { setsid nohup bash -c 'env CPUS=$CPUS THREADS=$THREADS bash $T/bin/job1446.sh $TAG > bean-s$TAG.log 2>&1; echo \$? > bean-s$TAG.rc' > /dev/null 2>&1 < /dev/null & } && echo started" < /dev/null >> "$LOG" 2>&1
  } || { say "the remote start failed: $(tl)"; "$TTP" note "t1446: the start of $TAG on $A failed at $(pst): $(tl)" > /dev/null 2>&1; exit 7; }
  : > "$M/launched"
  du=$(timeout 60 $SSH "$A" "du -sh $T | cut -f1" < /dev/null 2> /dev/null)
  sh=$(python3 -I -c 'import json,sys; t=json.load(open(sys.argv[1]))["tensors"]; print("video %s, audio %s" % (t["rows-video"]["sha256"][:16], t["rows-audio"]["sha256"][:16]))' "$D/noise-s$TAG/noise.json" 2> /dev/null)
  "$TTP" note "task #1446: Flash CPU reference of the tracking shot started on $A at $(pst): $WHATX. Job bean-s$TAG under $T on the box's raid (du -sh $du), CPUs $CPUS, $THREADS threads, $DUR (an estimate); Quad told first, box change entry added, both status files read ($(echo "$okline" | cut -c1-260)). Start noise sha256 of the bytes: $sh; beside task 1445's twin record: $(echo "$cmp" | cut -c1-200). The RATE note (flash-cpu $RT) follows forward 1, ROWS flash-cpu hitch at the end." > /dev/null 2>&1
  "$TTP" obligation progress o569 "Flash CPU reference, tracking shot 124 frames $SIZE seed 44, started on $A at $(pst) (job bean-s$TAG in $T)" --task 1446 > /dev/null 2>&1
  say "launched bean-s$TAG on $A"
fi
if [ "$TAG" = 44-124f-track ] && ! grep -q -s -E '^(equal|DIFFERS)' "$D/noise-s$TAG.cmp"; then  # task 1445's noise record may come later
  ( end=$(( $(date +%s) + 21600 ))
    while [ "$(date +%s)" -lt $end ]; do
      o=$(python3 -I "$E/noisecmp1446.py" "$TAG" 2>&1 | head -c 400); rc=${PIPESTATUS[0]}
      [ "$rc" = 3 ] && { sleep 300; continue; }
      echo "[$(date -u +%FT%TZ)] noise compare (rc $rc): $o" >> "$LOG"
      more=; [ "$rc" = 4 ] && more=" The render goes on (the hitch question does not hinge on equal noise); the next run of task 1446 decides on a render from the twin's noise."
      "$TTP" note "t1446: start noise of the 124-frame tracking-shot reference beside task 1445's twin record at $(pst): $(echo "$o" | cut -c1-300)$more" > /dev/null 2>&1
      break
    done ) > /dev/null 2>&1 < /dev/null &
fi
WHAT=$WHATX RTAG=$RT POST=$E/hitch1446.sh THREADS=$THREADS CPUS=$CPUS exec bash "$E/bean/watch1446.sh" "$A" "$TAG" "$T"
