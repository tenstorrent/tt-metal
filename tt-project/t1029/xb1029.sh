#!/bin/bash
# t1029 (coordinator's update of 04:55 PST 11-30): forward 3 of the torch fp32 reference from the device's own input
# (tf3.pt) on an exabox node's CPUs, while blx04 does forward 4 and then forward 2. CPU-only Slurm jobs of at most 30
# minutes through the project's toolkit (fh-submit.sh --mode cpu), one after another from the block checkpoint
# (xbjob1029.sh is each job's job.sh); every ssh over the one shared connection, one call at a time.
#   - $Y/exabox.active holds this driver's pid while it may still deliver: go1029n.sh's step E waits for it.
#   - no node takes a job (05:35 PST: bh-glx-120-a07u08 ran another user's job, a07u02 had failed the cluster's fabric
#     health check, the others had no memory free or were held): asked again every 5 minutes. Left to blx04 when its
#     forward-2 check is done and no job of ours has started, or at $GIVEUP.
#   - after the first job: block 1's output there against the same block on blx04 (chk1029.sh, xbcmp1029.py: max abs
#     difference and PCC). Not the same: nothing from exabox is used.
#   - only bh-glx-120-a07u08 (a CPU-only node for us, taken only while Slurm shows it idle): on a busy device node
#     the job would queue behind another user's job while blx04 waits for the marker.
#   - 09:45 PST 11-30 (run 3824): a07u08 is drained; xb1029b.sh sets XB_NODES, XB_PART and XB_GIVEUP for an idle node
#     it has pre-checked and staged first (none worked on 11-30: see NOTES.md, "State at 09:55 PST").
# After a reboot or a stop: the same command again; the state file adopts the job that runs.
set -o pipefail
i=3
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029; Y=$D/tf$i
R=/data/smarton/fasth3/t1029; CONN=$P/harness/bin/fasth3-exabox-conn; XL="ttp lock exabox --"; CPU=$P/harness/bin/fasth3-cpu
NODES=${XB_NODES:-bh-glx-120-a07u08}; PART=${XB_PART:-bh_rev_c_sp4_A2A9}; MAXJOBS=5; GIVEUP=$(date -d "${XB_GIVEUP:-2026-11-30 17:30 UTC}" +%s)
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
source $P/harness/templates/chain/chainlib.sh
CHAIN_STATE=$T/xb1029.state; CHAIN_BACKEND=slurm; CHAIN_SSH="$XL $CONN ssh"; CHAIN_POLL=60; CHAIN_SUBMIT_TRIES=1; CHAIN_LOG=$D/xb/chain.log
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
pst() { TZ=America/Los_Angeles date -d "@$1" '+%H:%M:%S PST' 2>/dev/null || echo "$1"; }
say() { echo "[xb1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
tell() {  # key, text
  ttp note "$2" > /dev/null 2>&1; echo "$(now) rc=$? $2" >> $D/xb/notes.sent
  ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true
}
rx() { $XL $CONN ssh "$@"; }  # one remote command line
fetch() {  # remote file, local file: over the shared connection, checked by sha256
  local want got k
  for k in 1 2 3; do
    want=$(rx "sha256sum $1" 2>/dev/null | grep -oE '^[0-9a-f]{64}' | head -1)
    if [ -n "$want" ] && $XL bash -c "$CONN ssh 'cat $1' > $2.part"; then
      got=$(sha256sum $2.part | cut -d' ' -f1)
      [ "$want" = "$got" ] && mv $2.part $2 && return 0
    fi
    sleep 60
  done
  return 1
}
back() { say "$1"; tell xb-back "update: exabox does not deliver forward $i from the device input ($1): blx04 runs it itself after its forward-2 check. $(now)"; exit ${2:-3}; }

mkdir -p $D/xb $Y
[ -s $Y/tf$i.pt ] && { say "tf$i.pt is there"; exit 0; }
[ -s $Y/blk_tf$i.pt ] && { say "blx04 has started forward $i itself"; exit 0; }
echo $$ > $Y/exabox.active
trap 'rm -f $Y/exabox.active' EXIT
SUB="bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu --dir $R/job-tf$i --part $PART --node $NODES --time 30 --name t1029-tf$i --purpose 't1029 torch reference forward $i from the device input, CPU only'"

for n in $(seq $MAXJOBS); do
  refused=0
  while :; do  # until job n is submitted and has ended
    if [ $n = 1 ] && ! grep -qsP "^tf$i\.1\t(job|end)\t" $CHAIN_STATE; then
      [ -s $D/tf2/tf2.json ] && back "no node took a job before blx04 finished its forward-2 check" 0
      [ "$(date +%s)" -ge $GIVEUP ] && back "no node took a job by $(pst $GIVEUP)" 0
    fi
    chain_job tf$i.$n rx "$SUB"; rc=$?
    [ $rc = 11 ] || break
    refused=$((refused + 1))
    say "no job yet (try $refused): $(printf '%s\n' "${CHAIN_OUT_TEXT:-}" | tail -3 | tr '\n' ' ' | cut -c1-400)"
    [ $n = 1 ] || [ $refused -lt 6 ] || back "the node took no further job for 30 minutes after job $((n - 1)); the checkpoint stays on exabox" 5
    sleep 300
  done
  [ -n "${CHAIN_JOB_ID:-}" ] || back "the chain lost its job (chain_job rc $rc)" 6
  rep=$(rx "cd $R; grep -h JOB_RC job-tf$i/job-$CHAIN_JOB_ID.rc 2>/dev/null | head -1; ls tf$i/tf$i.pt tf$i/sub1.pt 2>/dev/null; echo REC \$(SLURM_TIME_FORMAT=%s sacct -n -X -P -j $CHAIN_JOB_ID -o NodeList,Start,End,State,ExitCode | head -1); grep -h 'MemAvailable\|loaded\|block' job-tf$i/job-$CHAIN_JOB_ID.out 2>/dev/null | (head -2; tail -2)" 2>/dev/null)
  IFS='|' read -r nd s e st ex <<<"$(printf '%s\n' "$rep" | sed -n 's/^REC //p')"
  jrc=$(printf '%s\n' "$rep" | grep -oP 'JOB_RC=\K[0-9]+' | head -1)
  log=$(printf '%s\n' "$rep" | grep -v '^REC \|JOB_RC\|\.pt$' | tr '\n' ';' | cut -c1-500)
  say "job $CHAIN_JOB_ID: $rep"
  tell xb-job$n "update: exabox Slurm job $CHAIN_JOB_ID (cluster exabox, node $nd, $(pst $s) to $(pst $e), CPU only: the torch reference's forward $i from the device input, part $n) ended $st, job script exit ${jrc:-?}. Its log: $log"
  if [ ! -s $D/xb/equiv.json ]; then  # before anything from exabox is trusted
    printf '%s\n' "$rep" | grep -q "sub1.pt$" || back "job $CHAIN_JOB_ID ended ($st, exit ${jrc:-?}) before block 1 was done" 4
    fetch $R/tf$i/sub1.pt $D/xb/sub1_exabox.pt || back "block 1's output could not be fetched" 4
    [ -s $D/xb/chk$i/sub1.pt ] || back "blx04's own block 1 is missing (chk1029.sh)" 4
    $CPU python $T/xbcmp1029.py $D/xb/sub1_exabox.pt $D/xb/chk$i/sub1.pt > $D/xb/equiv.tmp; crc=$?
    [ -s $D/xb/equiv.tmp ] || back "the block-1 comparison did not run (rc $crc)" 4
    tell xb-equiv "update: block 1 of forward $i from the device input, exabox node $nd against blx04 (every 16th token): $(cat $D/xb/equiv.tmp)"
    [ $crc = 0 ] || { mv $D/xb/equiv.tmp $D/xb/equiv.differs.json; back "block 1 on exabox is not the same as on blx04" 4; }
    mv $D/xb/equiv.tmp $D/xb/equiv.json
  fi
  if printf '%s\n' "$rep" | grep -q "tf$i/tf$i.pt$"; then
    fetch $R/tf$i/tf$i.pt $Y/tf$i.pt || back "tf$i.pt could not be fetched from exabox" 7
    tell xb-tf$i "update: forward $i from the device input is back from exabox after $n job(s) ($(now)); blx04's driver compares it with the device's forward $i next."
    say "done"; exit 0
  fi
  [ "${jrc:-}" = 75 ] || [ "$st" = TIMEOUT ] || back "job $CHAIN_JOB_ID ended $st with job script exit ${jrc:-?}" 8
done
back "forward $i was not finished in $MAXJOBS jobs" 9
