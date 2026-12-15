#!/bin/bash
# task 1917, R5 (ErosMax stream recipe, forward 1 of the small pass, fp32 then bf16) and then fl243 (forward 1, fp32) on
# yyz2-d35u02's host CPUs. CPU only: no device job, no sudo, no install. Detached on the project host:
#   r5start1917.sh <start, unix seconds>
# sleeps to the start (23:30 PST 12-14 by the serving project's word; `touch $P/r5-go` starts sooner, `touch $P/r5-hold`
# never), one box check, the staged files by sha256, 12 whole idle cores from a /proc/stat sample, starts r5chain1917.sh
# there, then watches it, pulls each forward-1 file, compares on yyz2-d30u08's host CPUs and posts the rows. Ends by itself.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
START=$1
BOX=yyz2-d35u02; T=${R5_T:-/mnt/raid/smarton/fasth3-d35u02/cpu1917}; LANE=/mnt/raid/smarton/fasth3-d35u02
VENV=/mnt/raid/smarton/fasth3-t1792/venv
P=${R5_P:-/home/smarton/fasth3/private/t1917}; L=${R5_L:-/home/smarton/fasth3/data/t1917/r5}; IN=${R5_IN:-/home/smarton/fasth3/data/t1917/r5-in}
CB=yyz2-d30u08; Q=${R5_Q:-/mnt/raid/smarton/fasth3-d30u08/t1917}; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
S=${R5_S:-ssh -o BatchMode=yes -o ConnectTimeout=12}  # the R5_ variables are only for the dry test (scratch/r5test1917.sh)
mkdir -p $L $P
hm() { TZ=America/Los_Angeles date ${1:+-d @$1} '+%H:%M PST'; }
say() { echo "$(hm) $*"; }
times() { local t="ROWS per-forward read, times: $1"; t=${t:0:870}; say "$t"; ttp note "$t" > /dev/null 2>&1; }
while [ "$(date +%s)" -lt "$START" ] && [ ! -e $P/r5-go ] && [ ! -e $P/r5-hold ]; do sleep 30; done
[ -e $P/r5-hold ] && { say "held by $P/r5-hold: no start"; exit 0; }
# 1. one box check (the box was power-cycled 18:52 PST)
timeout 30 $S $BOX true || { times "yyz2-d35u02 did not answer at $(hm): R5 does not start there; it follows R3's cores (about 02:55 PST 12-15), fl243 after it."; exit 20; }
# 2. a live stream holds the box: wait for it, at most 30 min
n=0
while :; do
  ttp occupancy $BOX --step test > /dev/null 2>&1; o=$?
  [ $o != 75 ] && break
  n=$((n + 1)); [ $n -ge 30 ] && { times "a live stream held yyz2-d35u02 for 30 min from $(hm $START): R5 does not start there; it follows R3's cores (about 02:55 PST 12-15)."; exit 21; }
  sleep 60
done
# 3. the staged files by sha256 (nice 19); R4's text state for fl243 is optional
timeout 300 $S $BOX "cd $T && nice -n 19 sha256sum -c --quiet -" < $IN/stage.sums > $L/stage-check.txt 2>&1 \
  || { times "R5 did not start on yyz2-d35u02 at $(hm): a staged file differs from its sha256 ($(head -n 1 $L/stage-check.txt | cut -c1-80)). The next run of task 1917 stages again."; exit 22; }
timeout 120 $S $BOX "cd $T; f=in/fl/text-state.pt; [ -e \$f ] && [ \"\$(nice -n 19 sha256sum < \$f | cut -c1-64)\" != 33ae6974c92e0b78273ae954c6773404b1cd92a9c680796698d74b599885d015 ] && mv \$f \$f.bad; rm -f stop; mkdir -p detach"
# 4. whole idle cores: CPU n and n+32 both under 10% busy over 30 s; cores 31 down to 3, never 0-2 (wekanode, the worker's first)
timeout 90 $S $BOX 'grep "^cpu[0-9]" /proc/stat; sleep 30; echo ---; grep "^cpu[0-9]" /proc/stat' > $L/stat.txt 2>/dev/null
CPUS=$(python3 - $L/stat.txt <<'PY'
import sys
a, b = open(sys.argv[1]).read().split("---")
def rd(t):
    d = {}
    for l in t.split("\n"):
        f = l.split()
        if f:
            v = [int(x) for x in f[1:9]]
            d[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return d
a, b = rd(a), rd(b)
busy = {c: 1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a if c in b}
ok = [c for c in range(31, 2, -1) if busy.get(c, 1) < 0.10 and busy.get(c + 32, 1) < 0.10][:12]
if len(ok) == 12:
    ok.sort()
    print(",".join(str(c) for c in ok + [c + 32 for c in ok]))
else:
    print("few:%d" % len(ok))
PY
)
case "$CPUS" in
  few:*|"") times "R5 did not start on yyz2-d35u02 at $(hm): only ${CPUS#few:} whole cores were idle in a 30 s sample (12 needed; the serving worker has the rest). R5 follows R3's cores (about 02:55 PST 12-15), fl243 after it."; exit 23 ;;
esac
# 5. start the chain there, and check the start by a second call (a launch ssh that times out is not a failed launch)
timeout 40 $S $BOX "cd $T && rm -f detach/r5chain.rc detach/r5chain.pid detach/r5-*.rc && (setsid nohup bash bin/r5chain1917.sh $T $LANE $VENV $CPUS 24 > detach/r5chain.log 2>&1 < /dev/null &)" < /dev/null
sleep 20
A=$(timeout 30 $S $BOX "p=\$(cat $T/detach/r5chain.pid 2>/dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ] && echo alive; cat $T/detach/r5chain.rc 2>/dev/null" < /dev/null | tr '\n' ' ')
case "$A" in alive*) ;; *) times "R5's start on yyz2-d35u02 at $(hm) failed (chain: ${A:-no answer}; last log line: $(timeout 30 $S $BOX "tail -n 1 $T/detach/r5-fp32.log $T/detach/r5chain.log 2>/dev/null" < /dev/null | tr '\n' ' ' | cut -c1-200))."; exit 24 ;; esac
T0=$(date +%s)
times "R5 (ErosMax stream recipe, forward 1 of the small pass, CPU only) started $(hm) on yyz2-d35u02: CPUs $CPUS (12 whole cores, idle in a 30 s sample), nice 19; the serving project was told (start 23:30 PST at its word). Expected: fp32 forward-1 file about $(hm $((T0 + 5400))), bf16 and the half-precision row about $(hm $((T0 + 10800))); then fl243 forward 1 (fp32) on the same cores, about $(hm $((T0 + 21600))). Estimates: no earlier run of this rig."
ttp obligation progress o942 "R5 CPU run started $(hm) on yyz2-d35u02 CPUs $CPUS (chain r5chain1917.sh; fp32, bf16, then fl243 forward 1)" > /dev/null 2>&1
# 6. watch: each 2 min one short call; pull a finished forward-1 file, compare when both of R5 are here
pull() {  # pull REMOTE-FOLDER LOCAL-FOLDER D30U08-FOLDER: forward00.pt by sha256 to the project host, then to yyz2-d30u08
  mkdir -p $L/$2
  timeout 1500 ttp copy -- rsync -a "--rsync-path=nice -n 19 rsync" "$BOX:$T/$1/forward00.pt" "$L/$2/forward00.pt" > /dev/null 2>&1 || return 1
  timeout 60 ttp copy -- rsync -a "--rsync-path=nice -n 19 rsync" "$BOX:$T/$1/record.json" "$L/$2/record.json" > /dev/null 2>&1
  h=$(timeout 300 $S $BOX "nice -n 19 sha256sum < $T/$1/forward00.pt" < /dev/null | cut -c1-64)
  [ -n "$h" ] && [ "$h" = "$(sha256sum < $L/$2/forward00.pt | cut -c1-64)" ] || return 1
  echo "$h  $2/forward00.pt" >> $L/pulled.sums
  timeout 60 $S $CB "mkdir -p $Q/$3" < /dev/null
  timeout 1500 ttp copy -- rsync -a "$L/$2/forward00.pt" "$CB:$Q/$3/forward00.pt" > /dev/null 2>&1 || return 1
  [ "$(timeout 300 $S $CB "nice -n 19 sha256sum < $Q/$3/forward00.pt" < /dev/null | cut -c1-64)" = "$h" ]
}
down=0; posted=0
while :; do
  sleep 120
  [ "$(date +%s)" -gt $((T0 + 36000)) ] && { times "the watcher of R5 on yyz2-d35u02 ended at its 10 h limit with the chain still open; the next run of task 1917 reads $T/detach."; exit 30; }
  W=$(timeout 40 $S $BOX "cd $T/detach && for n in fp32 bf16 fl243; do echo \$n=\$(cat r5-\$n.rc 2>/dev/null); done; echo chain=\$(cat r5chain.rc 2>/dev/null); p=\$(cat r5chain.pid 2>/dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ] && echo alive=1" < /dev/null 2>/dev/null | tr '\n' ' ')
  if [ -z "$W" ]; then
    down=$((down + 1)); [ $down = 15 ] && times "yyz2-d35u02 has not answered for 30 min (since $(hm $(( $(date +%s) - 1800 )))): R5's CPU run there may be gone; the watcher keeps asking."
    continue
  fi
  down=0
  for n in fp32 bf16; do
    case "$W" in *"$n=0 "*) [ -e $L/$n.ok ] || { pull ref-eros-fl-s42-$n $n in/cpu-eros243$([ $n = bf16 ] && echo -bf16) && touch $L/$n.ok && say "R5 $n: forward 1 pulled and on $CB"; } ;; esac
  done
  if [ $posted = 0 ] && [ -e $L/fp32.ok ] && [ -e $L/bf16.ok ]; then
    R=$(timeout 300 $S $CB "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I -c \"import torch; print(torch.load('in/cpu-eros243/forward00.pt', map_location='cpu', weights_only=False)['x'].shape[1])\"" < /dev/null 2>/dev/null | tr -dc 0-9)
    C=""; [ -n "$R" ] && [ "$R" -ge 32256 ] && C="--cond-rows $((R - 32256))"
    timeout 900 $S $CB "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py --ref in/cpu-eros243 --half in/cpu-eros243-bf16 --k 0 --rows-per-frame 448 $C" < /dev/null > $L/cmp-r5.txt 2> $L/cmp-r5.err
    N=$(grep -m 1 '^NOTE ' $L/cmp-r5.txt | cut -c6-)
    if [ -n "$N" ]; then
      X="ROWS per-forward read R5 ErosMax stream recipe (forward 1 of the small pass, 896x512, 243 frames, seed 42; CPU only, the authors' code in bfloat16 against fp32; rows ${R:-?}, condition rows ${C#--cond-rows }): $N The device side of this row is not run yet."
      X=${X:0:870}; echo "$X" > $P/note-r5-half.txt; say "$X"
      ttp note "$X" > /dev/null 2>&1
      ttp note --reply e507442db34a726d "$X [Authored by AI]" > $P/note-r5-half.id 2>&1
      ttp obligation progress o942 "R5 half-precision row posted $(hm): $P/note-r5-half.txt" > /dev/null 2>&1
    else
      times "R5's two forward-1 files are on yyz2-d30u08 but the compare gave no row ($(tail -n 1 $L/cmp-r5.err | cut -c1-200)); the next run of task 1917 runs it again."
    fi
    posted=1
  fi
  case "$W" in *"fl243=10 "*|*"fl243=0 "*) [ -e $L/fl243.ok ] || { pull ref-fl243-s42-fp32 fl243 in/cpu-fl243 && touch $L/fl243.ok && times "fl243 (plain first + last at 243 frames, seed 42): the authors' fp32 forward-1 file is here since $(hm) (yyz2-d35u02's host CPUs) and on yyz2-d30u08; its device job (one broker job) and its row follow in the next run of task 1917."; } ;; esac
  case "$W" in
    *"chain=0 "*) [ -e $L/fl243.ok ] && [ $posted = 1 ] && { say "the chain ended with 0; all pulled"; exit 0; } ;;
    *"chain= "*) case "$W" in *alive=1*) ;; *) times "R5's chain on yyz2-d35u02 is gone with no exit code at $(hm) (a restart of the box?); done so far: $W"; exit 31 ;; esac ;;
    *) c=$(echo "$W" | sed 's/.*chain=\([0-9]*\).*/\1/')
       [ $posted = 1 ] || [ ! -e $L/fp32.ok ] || [ ! -e $L/bf16.ok ] || continue
       times "the chain of R5 on yyz2-d35u02 ended with $c at $(hm) ($W); last log line: $(timeout 30 $S $BOX "cd $T/detach && tail -q -n 1 \$(ls -t r5-*.log | head -n 1)" < /dev/null 2>/dev/null | cut -c1-220)"
       exit $((c == 0 ? 32 : c)) ;;
  esac
done
