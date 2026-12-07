#!/bin/bash
# task 1420: the exabox arm of a seed's CPU reference render of the authors' HyperFlow code. Small files synced, the venv
# checked, then on the node, once: the seconds-long CPU-only pre-check job, the short staging batch (staged files, venv, a
# dry run, the queue read), the node still healthy after each; then render pieces (each resumes from the forwards kept)
# until ref-s<seed>/DONE. A piece that stepped aside for another tenant's waiting job (exit 75, yield1420.sh) is queued
# again five minutes later. A watcher posts ROWS hyperflow-cpu timing exabox (projected from block rows, then measured
# after forward 1); at the end the frames are fetched to blx04 and post1420.sh makes the pair inputs beside the device twins.
#   Launch: bash tt-project/t1420/start1420.sh 44   (picks the node, then ttp detach exa1420 ... exa1420.sh 44)
# A relaunch adopts the recorded jobs (chain_job). Node: <data>/exabox-state/node (pick1420.sh), a line of exabox/nodes-allowed.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; X=$R/tt-project/harness/bin/fasth3-exabox-conn; TTP=$R/tt-project/harness/bin/ttp
T=/data/smarton/fasth3/t1420; D=/home/smarton/fasth3/data/t1420; HOST=exabox-login; SEED=${1:-44}
source "$R/tt-project/harness/templates/chain/chainlib.sh"
ST=$D/exabox-state; mkdir -p "$ST"; CHAIN_STATE=$ST/chain.state; CHAIN_BACKEND=slurm; CHAIN_SSH="$X ssh"; CHAIN_POLL=180; CHAIN_LOG=$D/exa1420-chain.log
LOG=$D/exa1420.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
pst_at() { TZ=America/Los_Angeles date -d "@$1" +"%H:%M PST %m-%d"; }
rsh() { timeout 90 "$X" ssh "$1" < /dev/null; }
RS() { timeout 3000 rsync -a --partial -e "ssh $("$X" opts)" "$@" < /dev/null; }
node() { head -1 "$ST/node" 2> /dev/null || head -1 "$E/exabox/node"; }
healthy() { local s; s=$(rsh "sinfo -h -N -n $(node) -o %T | head -1") || return 1; case "$s" in idle | mixed | allocated | completing) return 0 ;; esac; say "node $(node) is '$s'"; return 1; }
die() { say "STOP: $*"; "$TTP" note "t1420: the exabox chain of seed $SEED stopped at $(pst): $(echo "$*" | cut -c1-700)" > /dev/null 2>&1; exit 1; }
field() { echo "$1" | grep -o "$2=[^ ]*" | head -1 | cut -d= -f2; }

blx04_row() {  # the blx04 render of the same seed: forward 1's measured seconds, or how long it has run
  local p=$D/ref-s$SEED/progress.jsonl s t0
  s=$(grep -h '"stage": "forward"' "$p" 2> /dev/null | head -1 | grep -o '"seconds": [0-9.]*' | grep -o '[0-9.]*$')
  if [ -n "$s" ]; then echo "blx04 (12 threads on shared CPUs 48-63): forward 1 took $s s (measured)"; return; fi
  t0=$(grep -h 'noise draw 3' "$D/ref-s$SEED/run.log" 2> /dev/null | tail -1 | grep -o '^\[[0-9:]*' | tr -d '[')
  echo "blx04 (12 threads on shared CPUs 48-63): forward 1 began ${t0:-?} UTC and has not ended at $(date -u +%T) UTC (no rate yet)"
}

watch_timing() {  # one projected note (a block row past block 8), one measured note (forward 1 kept), a result row per forward
  local st n blk b nb s proj=0 meas=0 seen=0
  while sleep 240; do
    st=$(rsh "bash $T/bin/status1420.sh $SEED") || continue
    n=$(field "$st" fwd); [ -n "$n" ] || continue
    while [ "$seen" -lt "$n" ]; do
      seen=$((seen + 1))
      "$TTP" progress report result --key "exa-s$SEED-f$seen" "exabox seed $SEED: forward $seen of 8 kept on $(node) at $(pst)" > /dev/null 2>&1
    done
    if [ $meas = 0 ] && [ "$n" -ge 1 ]; then
      meas=1
      s=$(echo "$st" | grep '^fwd:' | grep -o 'forward 1: [0-9.]* min' | grep -o '[0-9.]* min' | cut -d' ' -f1)
      "$TTP" note "ROWS hyperflow-cpu timing exabox (measured) at $(pst): authors' code (Video-Rebirth/hyperflow 1dd2f342) on CPU, fp32, dense attention, HyperFlow 8 forwards, 107 frames 1344x768, hedgehog ex4, seed $SEED. exabox $(node): forward 1 took ${s:-?} min (measured), so 8 forwards take about $(awk -v m="${s:-0}" 'BEGIN { printf "%.1f", m * 8 / 60 }') h; $n forwards kept now. $(blx04_row). Log: exabox $T/ref-s$SEED/run.log." > /dev/null 2>&1
      "$TTP" obligation progress o569 "exabox seed $SEED: forward 1 took ${s:-?} min on $(node), $n forwards kept at $(pst)" --task 1420 > /dev/null 2>&1
      say "timing note (measured): forward 1 ${s:-?} min"
    fi
    [ "$(field "$st" done)" = 1 ] && return 0
    blk=$(echo "$st" | grep '^blk:'); b=$(echo "$blk" | grep -o '"block": [0-9]*' | grep -o '[0-9]*$'); nb=$(echo "$blk" | grep -o '"blocks": [0-9]*' | grep -o '[0-9]*$')
    s=$(echo "$blk" | grep -o '"seconds": [0-9.]*' | grep -o '[0-9.]*$')
    if [ $proj = 0 ] && [ $meas = 0 ] && [ -n "$b" ] && [ "$b" -ge 8 ]; then
      proj=1
      "$TTP" note "ROWS hyperflow-cpu timing exabox (projected, an estimate: forward 1 still running) at $(pst): authors' code on CPU, fp32, dense attention, HyperFlow 8 forwards, 107 frames 1344x768, ex4, seed $SEED. exabox $(node): block $b of $nb of forward 1 after $s s, so a forward takes about $(awk -v s="$s" -v b="$b" -v n="$nb" 'BEGIN { printf "%.0f", s * n / b / 60 }') min and 8 forwards about $(awk -v s="$s" -v b="$b" -v n="$nb" 'BEGIN { printf "%.1f", s * n / b * 8 / 3600 }') h (a projection from the blocks, not a measured forward). $(blx04_row)." > /dev/null 2>&1
      say "timing note (projected): block $b/$nb at $s s"
    fi
  done
}

# ---- small files, venv ----
"$TTP" lock exabox -- timeout 600 rsync -a -e "ssh $("$X" opts)" "$E/ref1420.py" "$E/exabox/render-job.sh" "$E/exabox/precheck-job.sh" \
  "$E/exabox/status1420.sh" "$E/exabox/yield1420.sh" "$E/exabox/seccheck-job.sh" $HOST:$T/bin/ < /dev/null || die "the small files did not reach exabox (rsync failed)"
v=$(rsh "cat $T/venv.rc 2> /dev/null; test -e $T/ref-s$SEED/text-state.pt && echo TEXT_OK") || die "exabox not reached"
case "$v" in 0*TEXT_OK*) ;; *) die "exabox staging not ready (venv.rc and text-state.pt: '$(echo $v)'): run exabox/stage1420.sh $SEED" ;; esac

# ---- on this node, once: the seconds-long pre-check, then the staging batch, the node healthy after each ----
P=$ST/precheck-$(node).pass
if [ ! -e "$P" ]; then
  healthy || die "node $(node) is not idle, mixed or allocated: nothing submitted (pick another: exabox/pick1420.sh)"
  for k in seccheck precheck; do
    chain_job "$k.$(node)" "$E/exabox/sub1420.sh" $k; cj=$?
    [ $cj -ge 11 ] && die "the $k job could not be submitted or was lost (chain_job $cj)"
    out=$(rsh "cat $T/jobs/$k-$(node)/job-$CHAIN_JOB_ID.out 2> /dev/null | tail -40 | cut -c1-300") || out=
    echo "exabox $CHAIN_JOB_ID $(node) '$k' read $(date -u +%FT%TZ) chain_job $cj" >> "$ST/JOBS.txt"
    say "$k job $CHAIN_JOB_ID on $(node): $(echo "$out" | tr '\n' '|' | cut -c1-1500)"
    echo "$out" | grep -q 'CHECK PASS' || die "$k job $CHAIN_JOB_ID on $(node) did not pass: $(echo "$out" | tail -8 | tr '\n' ' ' | cut -c1-600)"
    healthy || die "node $(node) is not healthy after $k job $CHAIN_JOB_ID: the render is not submitted there"
    "$TTP" note "t1420: exabox $k job passed on $(node) at $(pst) (Slurm job $CHAIN_JOB_ID), node healthy after: $(echo "$out" | grep -E '^nproc|^Mem:|MemAvailable|HugePages_(Total|Free)|^weights|^python|^yield|Model name|CHECK PASS' | tr '\n' ';' | tr -s ' ' | cut -c1-700)" > /dev/null 2>&1
    echo "$out" > "$ST/$k-$(node).out"
  done
  date -u +%FT%TZ > "$P"
fi

# ---- render pieces ----
watch_timing & WATCH=$!
trap 'kill $WATCH 2> /dev/null' EXIT
last=-1; stall=0; aside=0
for n in 1 2 3 4 5 6 7 8 9 10 11 12; do
  chain_job "s$SEED.p$n" "$E/exabox/sub1420.sh" render "$SEED"; cj=$?
  [ $cj -ge 11 ] && die "seed $SEED piece $n could not be submitted or its job was lost (chain_job $cj)"
  st=$(rsh "bash $T/bin/status1420.sh $SEED $CHAIN_JOB_ID") || { sleep 90; st=$(rsh "bash $T/bin/status1420.sh $SEED $CHAIN_JOB_ID"); }
  say "seed $SEED piece $n (job $CHAIN_JOB_ID, chain_job $cj): $(echo "$st" | tr '\n' '|' | cut -c1-1500)"
  echo "exabox $CHAIN_JOB_ID $(node) 'seed $SEED piece $n' read $(date -u +%FT%TZ) $(echo "$st" | head -1)" >> "$ST/JOBS.txt"
  f=$(field "$st" fwd); f=${f:-0}
  "$TTP" obligation progress o569 "exabox render seed $SEED piece $n (Slurm job $CHAIN_JOB_ID on $(node)) read at $(pst): $(echo "$st" | head -1)" --task 1420 > /dev/null 2>&1
  [ "$(field "$st" done)" = 1 ] && break
  if echo "$st" | grep -q '^rc: JOB_RC=75 '; then  # stepped aside between two forwards: the waiting job gets five minutes of a free node
    aside=$((aside + 1))
    "$TTP" note "t1420: the exabox render of seed $SEED stepped aside on $(node) at $(pst) with $f of 8 forwards kept (Slurm job $CHAIN_JOB_ID): $(rsh "grep -h 'stepping aside' $T/ref-s$SEED/run.log | tail -1 | cut -c1-300"). The next piece is queued in five minutes, behind that job." > /dev/null 2>&1
    last=$f; stall=0; sleep 300; continue
  fi
  if [ "$f" -le "$last" ]; then stall=$((stall + 1)); else stall=0; fi
  last=$f
  [ $stall -ge 2 ] && die "seed $SEED made no new forward in two pieces in a row (last job $CHAIN_JOB_ID): $(echo "$st" | tail -5 | tr '\n' ' ' | cut -c1-600)"
done
[ "$(field "$st" done)" = 1 ] || die "seed $SEED is not done after 12 pieces ($aside stepped aside): $(echo "$st" | head -1)"

# ---- frames to blx04, the pair inputs ----
F=$D/ref-exabox-s$SEED; mkdir -p "$F"
"$TTP" lock exabox -- timeout 3000 rsync -a --partial -e "ssh $("$X" opts)" --exclude 'forward*.pt' --exclude 'noise-*.pt' $HOST:$T/ref-s$SEED/ "$F"/ < /dev/null || die "the frames of seed $SEED were not fetched (rsync failed); they are on exabox in $T/ref-s$SEED/frames"
say "fetched: $(ls "$F/frames" | wc -l) frames in $F"
C=/home/smarton/fasth3/data/t1419/post/clips; twins=()
for a in hfs hfo; do c=$C/$a-ex4s-n107-f8-a-s$SEED-raw.mp4; [ -f "$c" ] && twins+=("$a-s$SEED=$c"); done
REFDIR=$F REFCLIP=$D/post-exabox-s$SEED/ref-s$SEED.mp4 OUT=$D/post-exabox-s$SEED DIRECT=1 "$E/post1420.sh" "$SEED" "${twins[@]}" >> "$LOG" 2>&1; prc=$?
say "post1420.sh rc $prc: $D/post-exabox-s$SEED"
"$TTP" note "t1420: the exabox CPU reference of seed $SEED ended and its frames are on blx04 at $(pst): $F/frames ($(ls "$F/frames" | wc -l) frames); pair inputs beside the device twins in $D/post-exabox-s$SEED (post1420.sh rc $prc). The read of the rows follows." > /dev/null 2>&1
"$TTP" lock exabox -- timeout 3000 rsync -a --partial -e "ssh $("$X" opts)" --include 'forward*.pt' --exclude '*' $HOST:$T/ref-s$SEED/ "$F"/ < /dev/null || say "the forward files were not fetched (kept on exabox)"
exit $prc
