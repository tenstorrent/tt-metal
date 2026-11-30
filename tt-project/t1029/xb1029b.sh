#!/bin/bash
# t1029, run 3824 (09:45 PST 11-30): forward 3 of the torch reference from the device's own input on an exabox node new
# to FastH3 (default bh-glx-110-a10u02, partition bh_110a_quad9: idle at 09:42 PST, but that partition refused every single-node job: sbatch "Unspecified error"; a09u20 in bh_110a_sc16 had 21 G free memory, so no node ran it on 11-30), CPU only, while blx04 runs the
# forward-2 check. In the charter's order for a new node: 1. the seconds-long pre-check batch (jobs/node-check.sh as
# stage-check-<node>), 2. a staging batch of ours that must end clean with the node still healthy (CPU only: the
# forward-3 job's own script stopped after block 1; this task runs no device job), 3. xb1029.sh on that node (30-minute
# jobs from the block checkpoint, block 1 checked against blx04's before anything is used).
# $Y/exabox.active holds this pid from the start (xb1029.sh keeps it: exec), so go1029n.sh waits at forward 3.
# After a reboot or a stop: the same command again; the state file adopts the job that runs.
set -o pipefail
i=3; N=${1:-bh-glx-110-a10u02}; PT=${2:-bh_110a_quad9}; S=${N##*-}
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029; Y=$D/tf$i
R=/data/smarton/fasth3/t1029; CONN=$P/harness/bin/fasth3-exabox-conn; XL="ttp lock exabox --"
source $P/harness/templates/chain/chainlib.sh
CHAIN_STATE=$T/xb1029.state; CHAIN_BACKEND=slurm; CHAIN_SSH="$XL $CONN ssh"; CHAIN_POLL=60; CHAIN_SUBMIT_TRIES=1; CHAIN_LOG=$D/xb/chain.log
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
pst() { TZ=America/Los_Angeles date -d "@$1" '+%H:%M:%S PST' 2>/dev/null || echo "$1"; }
say() { echo "[xb1029b] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
tell() {  # key, text
  ttp note "$2" > /dev/null 2>&1; echo "$(now) rc=$? $2" >> $D/xb/notes.sent
  ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true
}
rx() { $XL $CONN ssh "$@"; }
back() { say "$1"; tell xb-back "update: exabox does not deliver forward $i from the device input ($1): blx04 runs it itself after its forward-2 check. $(now)"; exit ${2:-3}; }
step() {  # chain key, job folder, minutes, job name, what it is: one batch, its record as a note; sets jrc, st, nstate
  local rc rep nd s e ex
  chain_job $1 rx "bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu --dir $R/$2 --part $PT --node $N --time $3 --name $4 --purpose 't1029 $5, CPU only'"; rc=$?
  [ $rc != 11 ] || back "$N took no job ($5): $(printf '%s\n' "${CHAIN_OUT_TEXT:-}" | tail -2 | tr '\n' ' ' | cut -c1-300)" 0
  [ -n "${CHAIN_JOB_ID:-}" ] || back "the chain lost its job ($5, chain_job rc $rc)" 6
  rep=$(rx "cd $R; grep -h JOB_RC $2/job-$CHAIN_JOB_ID.rc 2>/dev/null | head -1; echo LOG \$(tail -3 $2/job-$CHAIN_JOB_ID.out 2>/dev/null | tr '\n' ';' | cut -c1-400); echo REC \$(SLURM_TIME_FORMAT=%s sacct -n -X -P -j $CHAIN_JOB_ID -o NodeList,Start,End,State,ExitCode | head -1); echo NODE \$(sinfo -h -p $PT -n $N -o '%T' | head -1)")
  IFS='|' read -r nd s e st ex <<<"$(printf '%s\n' "$rep" | sed -n 's/^REC //p')"
  jrc=$(printf '%s\n' "$rep" | grep -oP 'JOB_RC=\K[0-9]+' | head -1); nstate=$(printf '%s\n' "$rep" | sed -n 's/^NODE //p')
  say "job $CHAIN_JOB_ID ($5): $(printf '%s' "$rep" | tr '\n' ' ')"
  tell xb-$1 "update: exabox Slurm job $CHAIN_JOB_ID (cluster exabox, node $nd, $(pst $s) to $(pst $e), CPU only: $5) ended $st, job script exit ${jrc:-?}; the node is '$nstate' after it. Its log: $(printf '%s\n' "$rep" | sed -n 's/^LOG //p')"
}
mkdir -p $D/xb $Y
[ -s $Y/tf$i.pt ] && { say "tf$i.pt is there"; exit 0; }
[ -s $Y/blk_tf$i.pt ] && { say "blx04 has started forward $i itself"; exit 0; }
[ -s $Y/exabox.active ] && kill -0 "$(cat $Y/exabox.active)" 2>/dev/null && { say "pid $(cat $Y/exabox.active) holds forward $i"; exit 0; }
echo $$ > $Y/exabox.active
trap 'rm -f $Y/exabox.active' EXIT
step chk.$S job-chk-$S 2 stage-check-$N "pre-check of $N (seconds, no device use)"
[ "${jrc:-}" = 0 ] || back "the pre-check of $N did not pass (job $CHAIN_JOB_ID $st, exit ${jrc:-?})" 4
step stg.$S job-stg-$S 10 t1029-cpustage "staging batch on $N: the forward-$i job stopped after block 1"
[ "${jrc:-}" = 0 ] || back "the staging batch on $N did not end clean (job $CHAIN_JOB_ID $st, exit ${jrc:-?})" 4
case $nstate in idle|allocated|mixed) ;; *) back "$N is '$nstate' after the staging batch" 4;; esac
say "$N passed the pre-check and the staging batch: xb1029.sh takes over"
trap - EXIT
XB_NODES=$N XB_PART=$PT XB_GIVEUP="$(date -u -d '+40 min' '+%F %T UTC')" exec bash $T/xb1029.sh
