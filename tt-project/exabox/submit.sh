#!/bin/bash
# tt-project/exabox/submit.sh: run a FastH3 job on an exabox Blackhole galaxy node through Slurm (sbatch).
# Every job is queued at once with plain sbatch and Slurm decides when it starts: no idle-time condition
# (user msg #1027: "don't ever wait. queue tests right away").
# Read tt-project/exabox/EXABOX.md first. Everything runs to its end on the cluster by itself (the one shared
# connection to exabox-login, kept by fasth3-exabox-conn, can be down for a while); results are fetched afterwards.
#
#   submit.sh <local worktree> <job script> [--time MIN] [--node N] [--tree2 <worktree>] [--with FILE]...
#             [--env K=V]... [--name S] [--purpose TEXT] [--build-time MIN] [--prewarm] [--wait-node MIN] [--repeat N]
#       syncs the worktree (its HEAD by git bundle, its uncommitted and untracked files as a patch) to
#       /data/smarton/fasth3/trees/<worktree folder name>, builds it in a CPU-only job when its compiled sources
#       changed, then runs the job script as one device job (10 min; --time up to 30, never 20) on one node. Prints the run
#       name, the remote run folder and the retry_when line.
#       An idle candidate node is taken first; when all are busy the job waits in Slurm's queue behind the jobs
#       on the least busy one. Our jobs use at most 4 different nodes (EXABOX.md, Rules): a further job queues on one of those.
#       --wait-node MIN: only for when nothing can be queued at all (no candidate takes jobs, or --node names a
#       fifth node): the run's driver tries again every 2 min for up to MIN minutes (at most 600). Default 0.
#       --repeat N: run the device job up to N times (at most 12) while the job script exits 75, which means "out of
#       time, progress kept" (a cold node type fills its caches over several 10-minute jobs). Default 1.
#   submit.sh <local worktree> --build-only [--time MIN] [--node N] [--prewarm]     sync and build, no device job
#       Only partition bh_wan_machines and only its eight b-row nodes (task #1516): --part <other> or --node <a node
#       that is not one of them or that sinfo does not list in the partition> ends with one line and exit 75.
#   submit.sh status <run>      exit 0: ended (prints the result), 1: still queued or running, 255: the shared connection is down. Read-only.
#   submit.sh cancel <run>      stop the run: its driver (by pid) and its queued or running jobs (scancel by id)
#   submit.sh fetch <run> [dest]   copy the run folder here (default /home/smarton/fasth3/data/exabox/<run>)
#   submit.sh resume <run>      start the run's driver again after the login node lost it (adopts its jobs)
#   submit.sh nodes [N,N]       read-only: which of our candidate nodes take a job now (idle or busy), and why not
#   submit.sh jobs              rewrite tt-project/exabox/JOBS.md from the cluster's records and commit it
#   submit.sh move [--dry] [--by WHO] <jobid>...   re-point pending jobs of ours to a cleared node of ours with a
#       shorter line (remote/fh-move.sh has the rules); the job id stays; each move is a line in JOBS.md
#   submit.sh automove [--dry]  for a schedule, every 5 min: each pending job of ours that was submitted for node
#       "auto" goes to a node of ours that is free now (remote/fh-move.sh --auto); one JSON line per move; every
#       remote call has a time limit, the run 200 s (FH_AUTOMOVE_S): a stalled connection ends it with exit 0
# Limits it enforces (fh-submit.sh on the login node, right before sbatch): our jobs use at most 4 nodes at a time;
# never a keep-off, held, drained, down or reserved node, one under 32/32 chips or a bh_sc36_2 node; no qos or
# priority option, and never a job that would preempt (Slurm is asked with `sbatch --test-only` first: one
# "[fh-guard] refused" line with the job ids, exit 75); device job <= 30 min (default 10), build job <= 30 min, never 20.
set -o pipefail
ROOT=${FH_LOCAL_ROOT:-/home/smarton/fasth3/tt-metal}; X=$ROOT/tt-project/exabox; H=exabox-login; F=${FH_REMOTE_ROOT:-/data/smarton/fasth3}
# One connection for every call (user msg #1120, 11-27: the login node refused new ssh connections with "Exceeded
# MaxStartups"; the tunnel was fine): every ssh and rsync here goes over the shared master that fasth3-exabox-conn
# keeps, and none opens its own. While it is down a call fails here at once with rc 255: never retry it in a loop
# or by another route, wait with retry_when: $CONN up
CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn
SSHO=$($CONN opts)
SSH="$CONN ssh"
# The project's exabox lock is held for one remote call at a time, not for the whole call (task 877): another
# task's fetch or submit waits for one ssh or rsync of ours, not for all of them; nodes and status take no lock.
# FH_LOCKED=1: the caller holds the lock itself. A lock that stays busy for ttp's wait limit ends the call with
# exit 75 and nothing started; once the run's driver is started, a busy lock only skips the JOBS.md refresh.
TTP=$ROOT/tt-project/harness/bin/ttp
lk() { if [ -n "${TTP_RUN_DIR:-}${TTP_PROJECT:-}" ] && [ -z "${FH_LOCKED:-}" ]; then $TTP lock ${FH_LOCK_WAIT:+--timeout $FH_LOCK_WAIT} exabox -- "$@"; else "$@"; fi; }
busy() { say "the exabox lock stayed busy: $1: retry_when: $TTP lock --probe exabox"; exit 75; }
call=lk  # how jobs_md makes its remote call: automove sets its time-limited one
lk1() { local what=$1 rc; shift; lk "$@"; rc=$?; [ $rc != 75 ] || busy "$what"; return $rc; }  # a busy lock ends the call
say() { echo "[exabox] $*" >&2; }
die() { say "$*"; exit 5; }
up() { $CONN up || { say "the shared connection to $H is down ($($CONN status 2>&1)): retry_when: $CONN up"; exit 255; }; }
run_ok() { case $1 in ''|*[!A-Za-z0-9._-]*) die "bad run name '$1'";; esac; }
jobs_md() {
  local tmp; tmp=$(mktemp)
  if $call $SSH "cat $F/alloc.log 2>/dev/null; echo ----; TZ=UTC sacct -n -X -P -u \$USER -S \$(head -1 $F/alloc.log 2>/dev/null | cut -c1-10) \
      -o JobID,JobName,NodeList,Partition,Start,End,State,ExitCode 2>/dev/null | grep -vi topology" > $tmp 2>/dev/null; then
    python3 $X/jobs_md.py < $tmp > $X/JOBS.md.new && mv $X/JOBS.md.new $X/JOBS.md
    if [ -n "$(git -C $ROOT status --porcelain -- tt-project/exabox/JOBS.md)" ] || ! git -C $ROOT ls-files --error-unmatch tt-project/exabox/JOBS.md > /dev/null 2>&1; then
      (cd $ROOT && tt-project/harness/bin/tp-commit "tt-project: exabox JOBS.md" tt-project/exabox/JOBS.md > /dev/null 2>&1) || say "JOBS.md updated but not committed: run tp-commit on it"
    fi
  else say "could not read the cluster's job records (or the exabox lock stayed busy); JOBS.md not refreshed: the next call refreshes it"; fi
  rm -f $tmp
}
case ${1:-} in
  nodes) $SSH "bash $F/bin/fh-submit.sh --check --mode device --node ${2:-auto}" 2>/dev/null; rc=$?; [ $rc = 0 ] || { echo "[exabox] the shared connection to $H is down ($CONN status) or the toolkit is missing"; exit 255; }; exit 0;;
  status)
    run_ok "$2"; R=$F/runs/$2
    out=$($SSH "cd $R 2>/dev/null || { echo NO_RUN; exit 0; }; cat chain.state 2>/dev/null | tr '\t' ' ' | sed 's/^/chain: /'; tail -4 run.log 2>/dev/null
      for j in \$(awk -F'\t' '\$2 == \"job\" { print \$3 }' chain.state 2>/dev/null | tail -1); do squeue -h -j \$j -o 'queue: job %i %T node=%N asked=%n (%r) left=%L' 2>/dev/null | grep -vi topology; done
      cat job-*.rc 2>/dev/null; if [ -f run.rc ]; then cat run.rc; elif kill -0 \$(cat driver.pid 2>/dev/null) 2>/dev/null; then echo RUNNING; else echo DRIVER_GONE; fi" 2>/dev/null)
    rc=$?; [ $rc = 0 ] || { echo "[exabox] run $2: the shared connection to $H is down ($CONN status)"; exit 255; }
    echo "$out"
    case $out in *NO_RUN*) echo "[exabox] no run $2 on exabox"; exit 0;; *RUN_RC=*) echo "[exabox] run $2 ended: fetch it with: $X/submit.sh fetch $2"; exit 0;;
      *DRIVER_GONE*) echo "[exabox] run $2: its driver is gone without a result: $X/submit.sh resume $2"; exit 0;; esac
    echo "[exabox] run $2 still queued or running"; exit 1;;
esac
case ${1:-} in
  jobs) up; jobs_md; cat $X/JOBS.md; exit 0;;
  fetch)
    run_ok "$2"; up; D=${3:-/home/smarton/fasth3/data/exabox/$2}; mkdir -p "$D"
    lk1 "nothing fetched" rsync -a --max-size=300m --exclude '*.bundle' --exclude home --exclude tmp -e "ssh $SSHO" $H:$F/runs/$2/ "$D"/ || { say "fetch failed"; exit 1; }
    jobs_md; echo "$D"; exit 0;;
  resume)
    run_ok "$2"; up; lk1 "the driver was not started" $SSH "cd $F/runs/$2 && { setsid nohup bash $F/bin/fh-run.sh $F/runs/$2 > driver.log 2>&1 < /dev/null & } ; sleep 2; cat driver.log" ; exit 0;;
  cancel)
    run_ok "$2"; up
    lk1 "nothing cancelled" $SSH "cd $F/runs/$2 || exit 1; p=\$(cat driver.pid 2>/dev/null); if [ -n \"\$p\" ] && grep -q fh-run /proc/\$p/cmdline 2>/dev/null; then kill \$p; fi
      for j in \$(awk -F'\t' '\$2 == \"job\" { print \$3 }' chain.state 2>/dev/null); do scancel \$j 2>/dev/null; done; sleep 3; cat run.rc 2>/dev/null; squeue -h -u \$USER -o 'left in the queue: %i %T node=%N asked=%n' 2>/dev/null | grep -vi topology"
    jobs_md; exit 0;;
  move)
    shift; for a in "$@"; do case $a in --dry|--by|[A-Za-z0-9#]*) ;; *) die "bad argument '$a'";; esac; case $a in *[!A-Za-z0-9#-]*) die "bad argument '$a'";; esac; done
    up; lk1 "nothing moved" rsync -a -e "ssh $SSHO" $X/remote/fh-move.sh $X/remote/fh-lib.sh $H:$F/bin/ || die "toolkit sync failed"
    lk1 "nothing moved" $SSH "bash $F/bin/fh-move.sh $*"; jobs_md > /dev/null; exit 0;;
  automove)  # no stdout while the connection is down or stalled or the lock is busy: the schedule's next run tries again
    [ -z "${2:-}" ] || [ "$2" = --dry ] || die "bad argument '$2'"
    $CONN up > /dev/null 2>&1 || exit 0
    # A connection that reports up can be stalled: at 16:11 and 16:22 PST 12-05 the calls below hung on one until the
    # schedule's 240 s kill (task 1374). So the run has FH_AUTOMOVE_S seconds, under the schedule's limit, and each
    # remote call is cut inside the lock (am): a cut call frees the lock and ends the run with exit 0 (am_end).
    end=$(( $(date +%s) + ${FH_AUTOMOVE_S:-200} )); ST=$ROOT/tt-project/state/exabox-conn/automove.cut
    am() {  # am SECONDS command...: one remote call; its lock wait and its time both fit in what the run has left
      local c=$1 s=$(( end - $(date +%s) - 5 )) w=${FH_LOCK_WAIT:-30}; shift
      [ $s -ge 10 ] || return 124
      [ $w -le $(( s / 2 )) ] || w=$(( s / 2 ))
      [ $c -le $(( s - w )) ] || c=$(( s - w ))
      FH_LOCK_WAIT=$w lk timeout -k 5 $c "$@"
    }
    am_end() {  # am_end RC WHAT: ends the run; a call cut by its time limit (124, 137 after the kill) is counted, and
      local n   # the 3rd such run in a row reports it on stdout, once
      case $1 in 124|137) ;; *) exit 0;; esac
      say "automove: $2 got no answer in its time though the shared connection reports up: left for the next run"
      n=$(( $(cat $ST 2>/dev/null || echo 0) + 1 )); { echo $n > $ST; } 2>/dev/null
      [ $n != 3 ] || echo '{"text": "exabox auto-move: 3 runs in a row got no answer from exabox-login in their time while the shared connection reports up (a stalled link?). No pending job is moved until it answers; fasth3-exabox-conn diagnose gives the verdict.", "severity": "low", "key": "exabox-automove-stalled"}'
      exit 0
    }
    am 60 rsync -a -e "ssh $SSHO" $X/remote/fh-move.sh $X/remote/fh-lib.sh $X/remote/fh-submit.sh $H:$F/bin/ 2>/dev/null; rc=$?
    [ $rc = 0 ] || { [ $rc = 75 ] || [ $rc = 255 ] || [ $rc = 124 ] || [ $rc = 137 ] || say "automove: toolkit sync failed (rc $rc)"; am_end $rc "the toolkit sync"; }
    if [ -n "${2:-}" ]; then out=$(am 90 $SSH "bash $F/bin/fh-move.sh --auto --dry" 2>/dev/null) || am_end $? "the dry run"; echo "$out"; exit 0; fi
    # The moves run with their output in a file on the login node, so a call that is cut here cannot kill fh-move.sh
    # between a move and its dependency update (its echo would get SIGPIPE); the next run brings the lines. A late
    # run still going holds automove.lock, and this one then does nothing. fh-move.sh itself has 150 s there.
    out=$(am 90 $SSH "cd $F || exit 3; exec 9> automove.lock; flock -n 9 || exit 0; timeout -k 5 150 bash bin/fh-move.sh --auto >> automove.out 2>/dev/null 9>&-; cat automove.out && : > automove.out" 2>/dev/null) || am_end $? "the move call"
    [ -z "${FH_AUTOMOVE_V:-}" ] || say "automove: the move call was answered (${#out} bytes of move lines)"
    rm -f $ST
    python3 $X/jobs_md.py --moves <<<"$out"
    case $out in *"MOVED job"*) call="am 45"; jobs_md > /dev/null 2>&1;; esac
    exit 0;;
  ''|-h|--help) sed -n 2,34p "$0"; exit 0;;
esac

W=$(readlink -f "$1") || die "no worktree $1"; shift
git -C "$W" rev-parse HEAD > /dev/null 2>&1 || die "$W is not a git worktree"
JOB=; BUILD_ONLY=0; MIN=; BUILD_MIN=30; NODE=auto; W2=; WITH=(); ENVS=(); NAME=; PURPOSE=; PREWARM=0; WAIT_NODE=0; REPEAT=1; SHARE_BUILD=0; PART=bh_wan_machines
if [ "${1:-}" = --build-only ]; then BUILD_ONLY=1; shift; else JOB=$(readlink -f "${1:?job script}") && [ -f "$JOB" ] || die "no job script"; shift; fi
while [ $# -gt 0 ]; do case $1 in
  --time) if [ $BUILD_ONLY = 1 ]; then BUILD_MIN=$2; else MIN=$2; fi; shift 2;; --build-time) BUILD_MIN=$2; shift 2;;
  --node) NODE=$2; shift 2;; --part) PART=$2; shift 2;; --tree2) W2=$(readlink -f "$2"); shift 2;; --with) [ -f "$2" ] || die "no file $2"; WITH+=("$(readlink -f "$2")"); shift 2;;
  --env) case $2 in [A-Za-z_]*=*) ENVS+=("$2");; *) die "--env takes K=V";; esac; shift 2;; --name) NAME=$2; shift 2;;
  --purpose) PURPOSE=$2; shift 2;; --prewarm) PREWARM=1; shift;; --share-build) SHARE_BUILD=1; shift;; --wait-node) WAIT_NODE=$2; shift 2;; --repeat) REPEAT=$2; shift 2;; *) die "unknown option $1";; esac; done
# only partition bh_wan_machines and only its eight b-row nodes (coordinator decision 06:18 PST 12-08, task #1516):
# anything else ends here with one line and exit 75, before any ssh. --part exists only to be refused. On the login
# node fh_guard (remote/fh-lib.sh) checks the node against the partition's sinfo node list as well.
OURS=$(sed -n 's/^FH_OURS="\(.*\)"$/\1/p' $X/remote/fh-lib.sh)
[ "$PART" = bh_wan_machines ] || { say "[fh-guard] refused: partition $PART: FastH3 uses exabox only through bh_wan_machines (task #1516)"; exit 75; }
for n in ${NODE//,/ }; do case " auto $OURS " in *" $n "*) ;; *) say "[fh-guard] refused: node $n is not one of FastH3's nodes of bh_wan_machines ($OURS) (task #1516)"; exit 75;; esac; done
MIN=${MIN:-10}
# never 20 min for any job: R-378b (user msg #945: no 1200 s setting of any kind)
CH="charter Resources, exabox: self-ending batch jobs at most 30 minutes each and never 20"
for m in "$MIN" "$BUILD_MIN"; do case $m in ''|*[!0-9]*|20) die "time limit $m refused: whole minutes, never 20 ($CH)";; esac; [ "$m" -le 30 ] || die "time limit $m min refused: at most 30 ($CH)"; done
# a device job: 10 min unless asked, at most 30 (coordinator decision 04:55 PST 11-27, charter Resources)
[ "$MIN" -ge 1 ] && [ "$MIN" -le 30 ] || die "a device job gets at most 30 min (--time $MIN), never 20 ($CH): split the run into jobs"
[ "$BUILD_MIN" -ge 1 ] || die "a build job gets at least 1 min"
case $WAIT_NODE in ''|*[!0-9]*) die "--wait-node takes whole minutes";; esac; [ "$WAIT_NODE" -le 600 ] || die "--wait-node is at most 600 min"
case $REPEAT in ''|*[!0-9]*) die "--repeat takes a count";; esac; [ "$REPEAT" -ge 1 ] && [ "$REPEAT" -le 12 ] || die "--repeat is 1 to 12"
T1=$(basename "$W" | tr -c 'A-Za-z0-9._\n-' '_'); T2=; [ -z "$W2" ] || T2=$(basename "$W2" | tr -c 'A-Za-z0-9._\n-' '_')
[ "$T1" != "$T2" ] || die "the two worktrees need different folder names"
NAME=${NAME:-$([ $BUILD_ONLY = 1 ] && echo build || basename "$JOB" .sh)-$T1}; case $NAME in *[!A-Za-z0-9._-]*) die "bad --name";; esac
PURPOSE=${PURPOSE:-${TTP_TASK:+t${TTP_TASK#t} }$NAME}
LT=${TTP_TASK:+t${TTP_TASK#t}}; LT=${LT:-fasth3}
RUN=$NAME-$(date -u +%m%dT%H%M%S); R=$F/runs/$RUN
up
TMP=$(mktemp -d); trap 'rm -rf $TMP' EXIT
lk1 "nothing submitted" rsync -a -e "ssh $SSHO" $X/remote/ $ROOT/tt-project/harness/templates/chain/chainlib.sh $H:$F/bin/ || die "toolkit sync failed"
G=$(lk1 "nothing submitted" $SSH "bash $F/bin/fh-submit.sh --guard --node $NODE" 2>&1 | tail -1); case $G in "[fh-guard] ok"*) ;; *) say "${G:-[fh-guard] no answer from the login node}"; exit 75;; esac
lk1 "nothing submitted" $SSH "mkdir -p $R $F/trees $F/runs" || die "cannot create $R"

sync_tree() {  # <local worktree> <remote tree name>: bundle (only what the remote lacks) + patch, then fh-sync.sh
  local w=$1 name=$2 sha bundle=- patch=- have excl gd idx rc
  sha=$(git -C "$w" rev-parse HEAD)
  lk $SSH "git -C $F/t48 cat-file -e $sha^{commit}" 2>/dev/null; rc=$?; [ $rc != 75 ] || busy "nothing submitted"
  if [ $rc != 0 ]; then
    have=$(lk $SSH "git -C $F/t48 for-each-ref --format='%(objectname)' refs/fh refs/heads | sort -u"); [ $? != 75 ] || busy "nothing submitted"
    excl=$(for h in $have; do git -C "$w" cat-file -e "$h^{commit}" 2>/dev/null && echo "^$h"; done)
    git -C "$w" bundle create -q $TMP/$name.bundle HEAD $excl || die "git bundle failed for $w"
    say "$name: sending $(du -h $TMP/$name.bundle | cut -f1) of commits (the tunnel moves about 2 MB/s)"
    bundle=$R/$name.bundle
  fi
  gd=$(git -C "$w" rev-parse --absolute-git-dir); idx=$TMP/$name.index; cp "$gd/index" $idx
  GIT_INDEX_FILE=$idx git -C "$w" add -A > /dev/null 2>&1; GIT_INDEX_FILE=$idx git -C "$w" diff --cached --binary HEAD > $TMP/$name.patch
  if [ -s $TMP/$name.patch ]; then
    [ "$(stat -c %s $TMP/$name.patch)" -le 30000000 ] || die "$name: uncommitted changes make a $(du -h $TMP/$name.patch | cut -f1) patch: commit them or clean the worktree"
    say "$name: uncommitted files go as a patch: $(GIT_INDEX_FILE=$idx git -C "$w" diff --cached --name-only HEAD | head -8 | tr '\n' ' ')"
    patch=$R/$name.patch
  else rm -f $TMP/$name.patch; fi
  for f in $TMP/$name.bundle $TMP/$name.patch; do [ ! -f $f ] || lk1 "nothing submitted" rsync -a -e "ssh $SSHO" $f $H:$R/ || die "$name: transfer failed"; done
  lk1 "nothing submitted" $SSH "bash $F/bin/fh-sync.sh $name $sha $bundle $patch" || die "$name: sync on exabox failed"
}
sync_tree "$W" $T1; [ -z "$W2" ] || sync_tree "$W2" $T2
{ printf 'TREES=%q\nNODE=%q\nMIN=%q\nBUILD_MIN=%q\nNAME=%q\nPURPOSE=%q\nBUILD_ONLY=%q\nPREWARM=%q\nWAIT_NODE=%q\nREPEAT=%q\nSHARE_BUILD=%q\n' "$T1${T2:+,$T2}" "$NODE" "$MIN" "$BUILD_MIN" "$NAME" "$PURPOSE" "$BUILD_ONLY" "$PREWARM" "$WAIT_NODE" "$REPEAT" "$SHARE_BUILD"; } > $TMP/run.env
: > $TMP/job.env; for e in "${ENVS[@]}"; do printf '%s=%q\n' "${e%%=*}" "${e#*=}" >> $TMP/job.env; done
[ $BUILD_ONLY = 1 ] || cp "$JOB" $TMP/job.sh
for f in "${WITH[@]}"; do cp "$f" $TMP/; done
rm -f $TMP/*.bundle $TMP/*.patch $TMP/*.index
lk1 "nothing submitted" rsync -a -e "ssh $SSHO" $TMP/ $H:$R/ || die "run folder transfer failed"
if [ $BUILD_ONLY != 1 ]; then
  # the lint is told the job's real limit. Its own cap is 600 s unless LINT_CAP says more (at most 1800), and
  # device-lint.sh carries no switch over its ssh: the same lint is called the same way here, with LINT_CAP for a job over 10 min
  # LINT_ROOT_MAX=97, for the login node only: the lint reads that node's root disk, which other users' files fill (94% on
  # 12-07); ours on it are 333M and jobs write only under /data (coordinator decision 14:25 PST 12-07, missing-entry-1451)
  LE=LINT_ROOT_MAX=97; [ "$MIN" -le 10 ] || LE="$LE LINT_CAP=1800"
  lk $SSH "$LE bash -s -- --device $(printf '%q ' --workdir $R --timeout $((MIN * 60)) "$LT" bash $R/job.sh)" < $ROOT/tt-project/harness/templates/blx03-runner/lint.sh
  lrc=$?; [ $lrc != 75 ] || busy "nothing submitted"; [ $lrc != 2 ] || { say "the device lint refused the job script: nothing submitted"; exit 2; }
  [ $lrc = 0 ] || say "device lint could not run (rc $lrc); continuing"
fi
lk1 "nothing submitted" $SSH "cd $R && { setsid nohup bash $F/bin/fh-run.sh $R > driver.log 2>&1 < /dev/null & } ; for i in \$(seq 20); do grep -qE '	(job|refused)' chain.state 2>/dev/null && break; [ -f run.rc ] && break; grep -q 'nothing could be queued now' run.log 2>/dev/null && break; sleep 5; done; cat run.log 2>/dev/null; cat run.rc 2>/dev/null"
jobs_md
echo "run=$RUN"
echo "remote=$H:$R"
echo "retry_when: $X/submit.sh status $RUN"
echo "then: $X/submit.sh fetch $RUN"
