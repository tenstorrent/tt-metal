#!/bin/bash
# task 1417: stages and runs CPU renders of the authors' code on one exabox node (no device is opened), one Slurm job at a time
# through the project's toolkit (fh-submit.sh, cpu mode) over the shared connection. A job is a piece of at most exabox/minutes
# (default 30): the python ends by itself at the piece's deadline with its state kept, and the next piece goes on.
# Relaunching this driver adopts the recorded jobs (chainlib state: exabox/chain.state; exabox/piece.KEY holds the last piece
# read). A file exabox/stop ends it before the next submit. Arms: exabox/arms.txt, a line is KEY SEED RECIPE UNET (exabox paths).
# Run: ttp detach exa1417 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1417/exa1417.sh
set -o pipefail
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/t1417; E=$H/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn
TTP=$R/tt-project/harness/bin/ttp; T=/data/smarton/fasth3/t1417; D=/home/smarton/fasth3/data/t1417; HOST=${EXA1417_HOST:-exabox-login}
source "$R/tt-project/harness/templates/chain/chainlib.sh"
CHAIN_STATE=$E/chain.state; CHAIN_BACKEND=slurm; CHAIN_SSH="$X ssh"; CHAIN_POLL=90; CHAIN_LOG=$D/exa1417-chain.log
say() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
pst() { TZ=America/Los_Angeles date +'%H:%M PST %m-%d'; }
node() { cat "$E/node" 2> /dev/null || echo none; }
rsh() { timeout 120 "$X" ssh "$@" < /dev/null; }
RS() { timeout 3000 rsync -az --partial -e "ssh $("$X" opts)" "$@" < /dev/null; }
die() { say "$*"; "$TTP" note "t1417 exabox chain stopped at $(pst): $*" > /dev/null 2>&1; exit 1; }

sync_small() {
  rsh "mkdir -p $T/bin/t1094 $T/in $T/jobs/stage $T/ref $T/venv-home $T/comfyui/models $T/comfyui/input $T/comfyui/output" || return 1
  RS --exclude .git --exclude models --exclude output --exclude input --exclude user --exclude temp --exclude __pycache__ \
    /home/smarton/fasth3/data/t1125/comfyui/ $HOST:$T/comfyui/ || return 1
  RS --include '*.py' --exclude '*' $R/tt-project/t1094/ $HOST:$T/bin/t1094/ || return 1
  RS $H/ref1417.py $E/render-job.sh $E/status1417.sh $E/requirements.txt $E/others1417.sh $E/precheck-job.sh $E/pick1417.sh $E/nodes-allowed $HOST:$T/bin/ || return 1
  RS $E/stage-job.sh $HOST:$T/jobs/stage/job.sh || return 1
  RS /home/smarton/fasth3/data/t1124/ex4-prompt.txt $HOST:$T/in/ex4-prompt.txt || return 1
  RS /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg $HOST:$T/in/first.jpg || return 1
}

fetch() {
  mkdir -p $D/ref-exabox/$1
  RS --exclude '*-fwd-[0-9].npy' --exclude '*-blk.pt' $HOST:$T/ref/$1/ $D/ref-exabox/$1/ || { say "fetch of $1 failed"; return 1; }
}

timing() {  # key, status text: posts ROWS olderos-cpu timing once projected (from a block checkpoint) and once measured
  local key=$1 st=$2 fwd b nb s x kind bf bl
  fwd=$(echo "$st" | grep '^fwd:' | grep -o 'p2-fwd-0.json:"seconds": [0-9.]*' | grep -o '[0-9.]*$')
  if [ -n "$fwd" ]; then
    [ -e $E/timing-measured ] && return 0
    x=$fwd; kind="measured, first forward"; touch $E/timing-measured $E/timing-projected
  else
    [ -e $E/timing-projected ] && return 0
    b=$(echo "$st" | sed -n 's/.*"block":\([0-9]*\).*/\1/p' | head -1); nb=$(echo "$st" | sed -n 's/.*"blocks":\([0-9]*\).*/\1/p' | head -1)
    s=$(echo "$st" | sed -n 's/.*"spent_seconds":\([0-9.]*\).*/\1/p' | head -1)
    [ -n "$b" ] && [ -n "$nb" ] && [ -n "$s" ] || return 0
    x=$(awk -v b=$b -v n=$nb -v s=$s 'BEGIN { printf "%.0f", s * n / (b + 1) }'); kind="projected from $((b + 1)) of $nb blocks in $s s"
    touch $E/timing-projected
  fi
  bl=$D/ref/ex4-s44-f107-card-olderos
  bf=$(grep -o '"seconds": [0-9.]*' $bl/p1-fwd-0.json 2> /dev/null | grep -o '[0-9.]*$')
  if [ -n "$bf" ]; then bf="its first low-res forward (736x416, card recipe) took $bf s"; else bf="its first low-res forward (736x416, card recipe) has not ended yet (model loaded 23:00 PST 12-06)"; fi
  "$TTP" note "ROWS olderos-cpu timing ($kind) at $(pst): authors' code (ComfyUI 89f6f3d5) on CPU, old Eros q7a, 107 frames 1344x768, served recipe (one pass, Euler, 4 forwards), $key.
exabox node $(node) (one thread per core): $x s a full-size forward ($kind). A clip is 4 such forwards plus the decode, run as pieces of at most $(cat $E/minutes 2> /dev/null || echo 30) minutes; each piece loads the model again.
blx04 (8 threads beside other tasks' work): $bf.
Out folder on exabox: $T/ref/$key; log: run.log there." > /dev/null 2>&1
}

arm() {  # KEY SEED RECIPE UNET
  local key=$1 seed=$2 recipe=$3 unet=$4 n n0 cj st sig last="" same=0
  [ -e $D/ref-exabox/$key/done.json ] && { say "$key: already fetched whole"; return 0; }
  n0=$(cat $E/piece.$key 2> /dev/null || echo 0)
  for n in $(seq $((n0 + 1)) 40); do
    [ -e $E/stop ] && { say "stop file: ends before $key piece $n"; exit 0; }
    chain_job "$key.p$n" "$E/sub1417.sh" render "$key" "$seed" "$recipe" "$unet"; cj=$?
    [ $cj -ge 11 ] && die "$key piece $n could not be submitted or its job was lost (chain_job $cj)"
    st=$(rsh "bash $T/bin/status1417.sh $key $CHAIN_JOB_ID") || { sleep 90; st=$(rsh "bash $T/bin/status1417.sh $key $CHAIN_JOB_ID"); }
    echo $n > $E/piece.$key
    case "$st" in "rc: JOB_RC=9 "*) touch $E/yielded ;; *) rm -f $E/yielded ;; esac  # a piece that stepped aside: sub1417.sh then waits for the others
    say "$key piece $n (job $CHAIN_JOB_ID, chain_job $cj): $(echo "$st" | tr '\n' '|' | cut -c1-1200)"
    echo "exabox $CHAIN_JOB_ID $(node) '$key piece $n' read $(date -u +%FT%TZ) $(echo "$st" | head -1)" >> $E/JOBS.txt
    sig=$(echo "$st" | grep '^sig:')
    [ -n "$sig" ] || { say "$key piece $n: no status read"; continue; }
    case "$st" in *WHOLE*)
      fetch "$key"
      "$TTP" note "t1417: the exabox clip $key is whole at $(pst) (authors' code on CPU, node $(node), $n pieces); frames under $D/ref-exabox/$key/frames; $(echo "$st" | grep '^fwd:'). The measures and the comparison with the device clip follow." > /dev/null 2>&1
      "$TTP" obligation progress o569 "exabox clip $key whole at $(pst); frames under $D/ref-exabox/$key/frames" --task 1417 > /dev/null 2>&1
      return 0 ;;
    esac
    if [ "$sig" = "$last" ]; then same=$((same + 1)); else
      same=0
      "$TTP" obligation progress o569 "exabox render $key piece $n (job $CHAIN_JOB_ID) at $(pst): $sig" --task 1417 > /dev/null 2>&1
    fi
    last=$sig
    if [ $same -ge 2 ]; then
      rsh "touch $T/ref/$key/chain-failed"; touch $E/failed.$key
      "$TTP" note "t1417: the exabox render $key made no progress in three pieces in a row and is stopped at $(pst) (last job $CHAIN_JOB_ID): $(echo "$st" | tail -4 | tr '\n' ' ' | cut -c1-600)" > /dev/null 2>&1
      return 1
    fi
    timing "$key" "$st"
  done
  return 1
}

say "driver start, node $(node)"
N=$(node)
grep -v '^#' $E/nodes-allowed | awk -v n="$N" '$1 == n' | grep -q . || die "exabox/node must name a node of exabox/nodes-allowed (coordinator, 00:27 and 00:50 PST 12-07)"
sync_small || die "the small files did not reach exabox (rsync or ssh failed)"
if [ ! -e $E/precheck.$N.pass ]; then  # a node new to us: the seconds-long CPU-only pre-check first
  [ -e $E/stop ] && { say "stop file"; exit 0; }
  chain_job precheck.$N "$E/sub1417.sh" precheck; cj=$?
  [ $cj -ge 11 ] && die "the pre-check job for $N could not be submitted or was lost (chain_job $cj)"
  st=$(rsh "cat $T/jobs/precheck-$N/job-$CHAIN_JOB_ID.rc 2> /dev/null | tr '\n' ' '; echo; grep -h 'node=\|hugepages\|mem_available\|^hf\|^squeue\|PRECHECK_' $T/jobs/precheck-$N/job-$CHAIN_JOB_ID.out 2> /dev/null | cut -c1-300")
  say "pre-check job $CHAIN_JOB_ID on $N (chain_job $cj): $(echo "$st" | tr '\n' '|')"
  echo "exabox $CHAIN_JOB_ID $N 'pre-check' read $(date -u +%FT%TZ) $(echo "$st" | head -1 | cut -c1-80)" >> $E/JOBS.txt
  case "$st" in *PRECHECK_PASS*) echo "$st" > $E/precheck.$N.pass ;; *) die "the pre-check of $N did not pass (job $CHAIN_JOB_ID): $(echo "$st" | tr '\n' ' ' | cut -c1-600)" ;; esac
  "$TTP" note "t1417 exabox pre-check passed at $(pst) on $N (Slurm job $CHAIN_JOB_ID, CPU only, seconds long): $(echo "$st" | grep 'hugepages\|mem_available' | tr '\n' ' ' | cut -c1-400)" > /dev/null 2>&1
fi
if ! rsh "test -e $T/STAGED" || [ ! -e $E/staged.$N ]; then  # a staging batch of ours on each node new to us
  ok=0
  for t in $(seq $(($(cat $E/piece.stage 2> /dev/null || echo 0) + 1)) 8); do
    [ -e $E/stop ] && { say "stop file"; exit 0; }
    chain_job stage.$t "$E/sub1417.sh" stage; cj=$?
    [ $cj -ge 11 ] && die "the staging job could not be submitted or was lost (chain_job $cj)"
    st=$(rsh "cat $T/jobs/stage/job-$CHAIN_JOB_ID.rc 2> /dev/null | tr '\n' ' '; test -e $T/STAGED && echo STAGED_OK; echo NODE_STATE=\$(sinfo -h -N -n $N -o %T | head -1); tail -12 $T/jobs/stage/job-$CHAIN_JOB_ID.out 2> /dev/null | cut -c1-330")
    echo $t > $E/piece.stage
    say "stage job $CHAIN_JOB_ID (chain_job $cj): $st"
    echo "exabox $CHAIN_JOB_ID $(node) 'staging $t' read $(date -u +%FT%TZ) $(echo "$st" | head -1 | cut -c1-80)" >> $E/JOBS.txt
    case "$st" in
      *NODE_STATE=drain* | *NODE_STATE=down*) die "node $N is not healthy after staging job $CHAIN_JOB_ID: $(echo "$st" | grep -o 'NODE_STATE=[a-z*+~#$@^-]*')" ;;
      *STAGED_OK*JOB_RC=0* | *JOB_RC=0*STAGED_OK*) ok=1; touch $E/staged.$N; break ;;
      *JOB_RC=3* | *JOB_RC=4*) die "staging job $CHAIN_JOB_ID failed: $(echo "$st" | tail -7 | tr '\n' ' ' | cut -c1-700)" ;;
    esac
  done
  [ $ok = 1 ] || die "staging is not whole after its jobs"
  "$TTP" note "t1417 exabox staging whole at $(pst) under $T on node $(node): ComfyUI 89f6f3d5, a venv with CPU torch, the text encoder, both VAEs and the upscaler, each checked by sha256 (the published ref2va file is fetched beside the first render); old Eros itself was already there. The renders start now, in pieces of at most $(cat $E/minutes 2> /dev/null || echo 30) minutes." > /dev/null 2>&1
fi
mapfile -t ARMS < <(grep -v '^#' $E/arms.txt | grep .)
for line in "${ARMS[@]}"; do
  set -- $line
  arm "$1" "$2" "$3" "$4" || say "arm $1 ended without a whole clip"
done
say "driver end"
