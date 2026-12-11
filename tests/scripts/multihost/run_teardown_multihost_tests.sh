#!/usr/bin/env bash
# Teardown sanity, multi-host (lane L1c of the plan, tt-metal #56902).
#
# One question: when a fault lands on a REMOTE host, does tt-run tear the whole job down correctly across every
# host? The single-host sanity lane cannot see this, so these cases need more than one host and run on SC4. Each case
# launches the C++ probe (sanity_mpi_probe.cpp) through tt-run, as every real job is launched, one rank per host, then
# asserts the teardown shape: the right exit code AND no rank left alive on any host.
#
# Run it yourself:
#   ./run_teardown_multihost_tests.sh --hosts host1,host2[,host3,...]
#   ./run_teardown_multihost_tests.sh --group teardown-sanity-docker --image IMAGE --mpi-interface IFACE [--image-build-dir DIR]
# Needs: at least two hosts, passwordless ssh between them (or TEARDOWN_REMOTE=srun inside a Slurm allocation that
# holds them, where the compute nodes have no ssh keys), tt-run (TEARDOWN_TTRUN, else tt-run on PATH, else the
# ttnn module), and mpicxx on the hosts when the build has no probe. The probe source is found under $TT_METAL_HOME
# (falls back to the current directory). Run it from the repository root.
set -uo pipefail

# --------------------------------------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------------------------------------
hosts=""
group=""
image=""
interface=""
build_dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --hosts|--group|--image|--mpi-interface|--image-build-dir)
      [[ -n ${2:-} && $2 != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      case $1 in
        --hosts) hosts=$2 ;;
        --group) group=$2 ;;
        --image) image=$2 ;;
        --mpi-interface) interface=$2 ;;
        --image-build-dir) build_dir=$2 ;;
      esac
      shift 2 ;;
    -h|--help) sed -n '2,/^set /{ /^#/p; }' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (try --help)"; exit 2;;
  esac
done

# Per-rank mpi-docker cases exercise a launcher outside the rank PID namespaces.
# For the SC4 teardown suite on two Docker SSH hosts, use the ordinary --hosts path below.
if [[ $group == teardown-sanity-docker ]]; then
    set -e
    build_dir=${build_dir:-./build}
    case "${hosts:-localhost}" in
        localhost|127.0.0.1|"$(hostname)"|"$(hostname -f)") ;;
        *) echo "The Docker tests use one local host. Omit --hosts or use localhost." >&2; exit 2 ;;
    esac
    # mpi-docker interpolates these arguments into the remote shell command.
    [[ $image =~ ^[a-zA-Z0-9][a-zA-Z0-9@:/_.-]*$ && $interface =~ ^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$ &&
       $build_dir =~ ^[a-zA-Z0-9_./-]+$ && $build_dir != -* ]] || {
        echo "Use --image IMAGE --mpi-interface IFACE [--image-build-dir DIR]." >&2; exit 2;
    }

    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
    work=$(mktemp -d)
    label="tt.mpi-teardown=${work##*/}"
    # Every container belongs to this invocation. Reap only this label on failure or interruption.
    cleanup() {
        local ids
        ids=$(docker ps -aq --filter "label=$label") || return 1
        if [[ -n $ids ]]; then docker rm -f $ids >/dev/null; fi
        rm -rf -- "$work"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    wrapper="$build_dir/tools/scaleout/tt-run-rank"
    probe="$build_dir/test/tt_metal/distributed/teardown_mpi_probe"
    mpi_docker=("$root/tools/scaleout/exabox/mpi-docker" --image "$image" --empty-entrypoint
                --mpi-interface "$interface" --docker-arg "--label=$label")

    run_case() {
        local name=$1 ranks=$2 expected=$3 rc=0
        shift 3
        echo "Running $name with $ranks containers"
        timeout -k 5 90 "${mpi_docker[@]}" --host "localhost:$ranks" --oversubscribe --bind-to none \
            --mca mpi_ft_enable 1 --mca pml ob1 --mca btl self,tcp -np "$ranks" \
            /usr/bin/env "$@" >"$work/log" 2>&1 || rc=$?
        cat "$work/log"
        [[ $rc -eq $expected ]] || { echo "$name exited $rc, expected $expected" >&2; return 1; }
        if grep -Eq 'forced \(SIGKILL\)|cannot connect to the PMIx server' "$work/log"; then
            echo "$name failed to shut down through PMIx" >&2; return 1
        fi
    }

    expect() {
        grep -Eq "$1" "$work/log" || { echo "Missing test result: $1" >&2; return 1; }
    }

    rank_mark() { expect "\\[probe r=$1 pid=[0-9]+ t=[0-9.]+\\] $2"; }

    run_case docker_tcp 2 0 PROBE_SCENARIO=clean "$wrapper" -- "$probe"
    for rank in 0 1; do
        rank_mark "$rank" "barrier_rc=MPI_SUCCESS"
        rank_mark "$rank" 'pid_namespace=pid:\[[0-9]+\]'
    done
    namespaces=$(grep -Eo 'pid_namespace=pid:\[[0-9]+\]' "$work/log" | sort -u | wc -l)
    (( namespaces == 2 )) || { echo "The ranks shared a PID namespace" >&2; exit 1; }

    run_case docker_peer_notification 2 3 PROBE_SCENARIO=job PROBE_ENDING=exit3 \
        PROBE_SURVIVOR_ACTION=handle_peer_exit "$wrapper" -- "$probe"
    rank_mark 0 "event: exit 1 3 0 "
    rank_mark 0 "work_done"
    if grep -q '"code":503,' "$work/log"; then echo "Unexpected job-wide STOP" >&2; exit 1; fi

    run_case docker_unhandled_notification 2 3 PROBE_SCENARIO=job PROBE_ENDING=exit3 "$wrapper" -- "$probe"
    expect '"code":503,.*"rank":0[,}]'
    rank_mark 0 "caught signal 15; exiting gracefully"

    # Docker removes each --rm container asynchronously, even after mpirun has returned.
    for ((i=0; i<50; ++i)); do
        ids=$(docker ps -aq --filter "label=$label")
        [[ -n $ids ]] || break
        sleep 0.1
    done
    [[ -z $ids ]] || { echo "Containers left after MPI exited: $ids" >&2; exit 1; }
    echo "Single-host MPI Docker teardown tests passed."
    exit 0
fi
[[ -z $group && -z $image && -z $interface && -z $build_dir ]] || { echo "Unsupported group or options (try --help)" >&2; exit 2; }

host_names() { tr ',' ' ' <<<"$hosts"; }  # "h1,h2" -> "h1 h2"
num_hosts=$(host_names | wc -w)
[ "${num_hosts:-0}" -ge 2 ] || { echo "::error::--hosts needs at least two hosts (got: '${hosts:-}')"; exit 2; }

last_host=$(host_names | awk '{print $NF}')  # the remote host we inject faults on
victim_rank=$((num_hosts - 1))               # one rank per host, so the last rank runs on last_host

# ssh/scp reach the peers as REMOTE_USER when it is set. The multihost CI (setup-multihost-job) provisions
# passwordless ssh for the 'user' account and syncs the workspace with `ssh -l user`, so that lane sets
# TEARDOWN_REMOTE_USER=user to reach the same account. Empty (the default) keeps a bare host, so a manual run
# uses your own account and keys.
REMOTE_USER="${TEARDOWN_REMOTE_USER:-}"
rtarget() { if [ -n "$REMOTE_USER" ]; then printf '%s@%s' "$REMOTE_USER" "$1"; else printf '%s' "$1"; fi; }
# The CI runner holds no host keys for the peers, so a strict check fails before anything runs; the same options as
# setup-multihost-job's own ssh to them.
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)
# A command on a host: ssh, or srun --overlap inside a Slurm allocation (TEARDOWN_REMOTE=srun). remote_sh_stdin
# runs a script read from stdin there.
remote_sh() {
  local host="$1"; shift
  if [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" bash -c "$*"
  else ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 "$(rtarget "$host")" "$*"; fi
}
remote_sh_stdin() {
  local host="$1"; shift
  if [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" env "$@" bash -s
  else ssh "${SSH_OPTS[@]}" "$(rtarget "$host")" "$* bash -s"; fi
}

# --------------------------------------------------------------------------------------------------------------
# build the probe and stage it on every host. The compile dir is a local mktemp under /tmp, which SC4 does NOT
# share across hosts (only the workspace is synced), so the copy is required, not a fallback. scp will not create
# the destination directory, so make it first on each host, and verify the probe actually landed and is runnable
# there — otherwise a worker that never got the probe would fail the launch, not the staging.
# --------------------------------------------------------------------------------------------------------------
# The probe the build made is preferred: it is built for the hosts, as every other rank of this lane is. A probe
# compiled here may not start there (the CI runner's glibc is newer than the hosts': "GLIBC_2.38 not found"), so
# each host also checks that its copy loads, and compiles its own from the source when it does not.
probe="$(mktemp -d)/teardown_mpi_probe"
probe_src="${TT_METAL_HOME:-$(pwd)}/tests/tt_metal/distributed/multiprocess/teardown_sanity/sanity_mpi_probe.cpp"
probe_built="${TT_METAL_HOME:-$(pwd)}/build/test/tt_metal/distributed/teardown_mpi_probe"
if [ -x "$probe_built" ]; then
  cp "$probe_built" "$probe"
else
  mpicxx -O1 -o "$probe" "$probe_src" || { echo "::error::the probe did not compile ($probe_src)"; exit 1; }
fi
probe_loads="ldd '$probe' 2>&1 | grep -q 'not found' && exit 1 || exit 0"
# Copy a file to the same path on a host, executable. Written under a temporary name and renamed: on the launch host
# (or a shared TMPDIR) the destination IS the source, which a direct write would truncate. usage: stage_file host src dest
stage_file() {
  local host="$1" src="$2" dest="$3"
  if [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then
    srun --overlap -N1 -n1 -w "$host" bash -c "cat > '$dest.staging.$$' && chmod +x '$dest.staging.$$' && mv -f '$dest.staging.$$' '$dest'" <"$src"
  else
    scp -q "${SSH_OPTS[@]}" "$src" "$(rtarget "$host"):$dest.staging.$$" \
      && remote_sh "$host" "chmod +x '$dest.staging.$$' && mv -f '$dest.staging.$$' '$dest'"
  fi
}
for host in $(host_names); do
  remote_sh "$host" "mkdir -p '$(dirname "$probe")'" \
    || { echo "::error::could not create the probe directory on $host"; exit 1; }
  for f in "$probe" "$probe_src"; do
    stage_file "$host" "$f" "$(dirname "$probe")/$(basename "$f")" \
      || { echo "::error::could not stage $(basename "$f") on $host"; exit 1; }
  done
  if ! remote_sh "$host" "$probe_loads"; then
    remote_sh "$host" "mpicxx -O1 -o '$probe' '$(dirname "$probe")/$(basename "$probe_src")'" >/dev/null 2>&1 || true
  fi
  remote_sh "$host" "test -x '$probe' && { $probe_loads; }" \
    || { echo "::error::the probe is not staged or does not load on $host ($probe): ldd says"; remote_sh "$host" "ldd '$probe'" 2>&1 | grep 'not found'; exit 1; }
done

# The pgrep/pkill pattern that matches ONLY this run's ranks: the probe path is a unique mktemp path, so a
# concurrent job's probe (under a different /tmp dir) is never counted or killed. The trailing character is
# bracketed (teardown_mpi_prob[e]) so the regex does not match the pgrep/pkill command's own wrapper shell, which
# carries the pattern in its cmdline — a bare pattern self-matches and would count/kill itself.
probe_pat="${probe%e}[e]"

# tt-run: an override (the CI lane points it at the PR's ttrun.py), then tt-run on PATH, then the module.
if [ -n "${TEARDOWN_TTRUN:-}" ]; then read -r -a ttrun_cmd <<<"$TEARDOWN_TTRUN"
elif command -v tt-run >/dev/null 2>&1; then ttrun_cmd=(tt-run)
else ttrun_cmd=(python3 -m ttnn.distributed.ttrun); fi
"${ttrun_cmd[@]}" --help >/dev/null 2>&1 || { echo "::error::tt-run is not runnable here: ${ttrun_cmd[*]}"; exit 1; }
# A stop that has to be forced is forced within the harness's own `timeout 120`.
ttrun_cmd+=(--stop-grace 30)

# One rank per host. tt-run starts one app context per rank, so -np or --map-by node in --mpi-args would multiply
# the ranks or pile them on the first host; a rankfile places rank r on host r. It sits under the working directory
# with a plain relative name, which is how tt-run hands it to PRRTE (--map-by rankfile:file=<path>; a ../ path is
# rejected). Pass the fault settings with each workload so remote ranks receive them in every MPI app context.
binding="$(mktemp --suffix=.yaml)"
{ echo "rank_bindings:"
  for r in $(seq 0 $((num_hosts - 1))); do printf '  - rank: %d\n    mesh_id: 0\n' "$r"; done
  echo 'mesh_graph_desc_path: "tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto"'
} >"$binding"
mkdir -p generated/teardown_sanity
rankfile="generated/teardown_sanity/rankfile_$$"
r=0; for host in $(host_names); do printf 'rank %d=%s slot=0\n' "$r" "$host"; r=$((r + 1)); done >"$rankfile"
# Leave nothing on any host, whatever ends the script (a failed case, a CI timeout or cancel): this run's probes
# (kill_stragglers), the probe directory staged on every host, the binding and the rankfile.
cleanup() {
  kill_stragglers >/dev/null 2>&1
  for host in $(host_names); do remote_sh "$host" "rm -rf '$(dirname "$probe")'" >/dev/null 2>&1; done
  rm -rf "$(dirname "$probe")"
  rm -f "$binding" "$rankfile"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Launch the probe through tt-run with the PROBE_* settings of the caller, under the harness's `timeout 120` (124 if
# the job never ends). usage: ttrun_job [more --mpi-args]. With bound=() the job runs unbounded, for a case that signals
# tt-run's own pid (timeout passes on only one signal).
bound=(timeout 120)
ttrun_opts=()  # tt-run's own options for the next ttrun_job (e.g. --job-timeout N)
ttrun_job() {
  local run=("${bound[@]}")
  [ -n "${exec_ttrun:-}" ] && run=(exec "${run[@]}")
  "${run[@]}" "${ttrun_cmd[@]}" "${ttrun_opts[@]}" --rank-binding "$binding" \
    --mpi-args "--rankfile $rankfile --oversubscribe --bind-to none --tag-output $*" \
    /usr/bin/env "PROBE_SCENARIO=$PROBE_SCENARIO" "PROBE_VICTIM=$victim_rank" "PROBE_NP=$num_hosts" "$probe"
}

# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------
# How many of this job's ranks are still alive on any host (should be 0 once the job has been torn down). Prints
# the count on success, or "ERROR" if any host could not be censused — `pgrep -c` prints 0 but EXITS 1 when there
# is no match, so the remote command ends in `|| true` to keep that a clean 0 (a bare `|| echo 0` would append a
# second line and break the arithmetic); ssh transport failure (e.g. rc 255) or a non-numeric count is treated as
# a census failure, not as zero survivors, so "nothing left" is never asserted from a census we could not take.
ranks_still_alive() {
  local total=0 host n
  for host in $(host_names); do
    n=$(remote_sh "$host" "pgrep -cf '$probe_pat' || true" 2>/dev/null)
    if [ $? -ne 0 ] || ! [[ "$n" =~ ^[0-9]+$ ]]; then echo "ERROR"; return 1; fi
    total=$((total + n))
  done
  echo "$total"
}

kill_stragglers() {
  local host
  for host in $(host_names); do remote_sh "$host" "pkill -9 -f '$probe_pat'" 2>/dev/null || true; done
}

# Kill ONLY this job's prted on $1. The rank on that host runs under this job's prted, so we find this run's rank
# by its unique probe path (pgrep -f "$probe_pat") and walk up the process ancestry (ps -o ppid=) to the first
# prted — that is our daemon, killed by its one PID. This scopes the fault to this job (a concurrent job's prted
# on a shared host is never touched) and fails loudly if there is no rank or no prted ancestor to kill, so a
# no-op injection cannot masquerade as a teardown. $probe_pat is expanded here and handed to the remote shell as
# PROBE_PAT, which keeps the remote script free of nested quoting.
kill_this_jobs_prted() {
  local host="$1"
  remote_sh_stdin "$host" "PROBE_PAT=$probe_pat" <<'REMOTE'
    rank=$(pgrep -f "$PROBE_PAT" | head -1)
    [ -n "$rank" ] || { echo "no rank matching the probe on this host"; exit 2; }
    pid=$rank
    while [ "${pid:-1}" -gt 1 ]; do
      if [ "$(ps -o comm= -p "$pid" 2>/dev/null | tr -d ' ')" = prted ]; then
        kill -9 "$pid" && { echo "killed this job's prted (pid $pid, ancestor of rank $rank)"; exit 0; }
        echo "found prted $pid but could not kill it"; exit 4
      fi
      pid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    done
    echo "rank $rank has no prted ancestor"; exit 3
REMOTE
}

# The census once the job has settled: polls up to 15 s for this job's ranks to be gone (a rank its wrapper is still
# stopping is not a leftover yet), then reports what is left.
settled_census() {
  local n
  for _ in $(seq 1 30); do
    n=$(ranks_still_alive)
    [ "$n" = 0 ] && break
    sleep 0.5
  done
  echo "$n"
}

failures=0
# assert a teardown shape. usage: expect <clean|torn_down> <name> <exit-code> [exact-code]
#   clean      -> the job must exit 0
#   torn_down  -> the job must exit non-zero, but NOT 124. 124 is this harness's own `timeout 120` killing a
#                 launcher that hung: the launcher never tore the job down itself, which is the failure these
#                 cases exist to catch, not a teardown. With [exact-code] given the job must exit exactly that
#                 code (137 for a rank killed by SIGKILL, 241 for the --timeout).
# in both cases nothing of this job may be left alive on any host.
expect() {
  local shape="$1" name="$2" rc="$3" exact="${4:-}"
  local alive problem=""
  alive=$(settled_census)
  if [ "$shape" = "clean" ] && [ "$rc" -ne 0 ]; then problem="expected exit 0, got $rc"; fi
  if [ "$shape" = "torn_down" ]; then
    if [ "$rc" -eq 0 ]; then
      problem="expected a non-zero exit, got 0"
    elif [ "$rc" -eq 124 ]; then
      problem="the launcher hung and this harness's timeout 120 killed it (rc 124); it did not tear the job down"
    elif [ -n "$exact" ] && [ "$rc" -ne "$exact" ]; then
      problem="expected exit $exact, got $rc"
    fi
  fi
  if ! [[ "$alive" =~ ^[0-9]+$ ]]; then
    problem="${problem:+$problem; }could not census the hosts (ssh/pgrep failed); cannot confirm the job was torn down"
  elif [ "$alive" -ne 0 ]; then
    problem="${problem:+$problem; }$alive rank(s) still alive on the hosts"
  fi
  if [ -z "$problem" ]; then
    echo "  PASS  $name  (exit $rc, nothing left)"
  else
    echo "::error::  FAIL  $name  ($problem)"; failures=$((failures + 1)); kill_stragglers
  fi
}

echo "=== hosts: $hosts  (one rank per host, victim = rank $victim_rank on $last_host)  tt-run: ${ttrun_cmd[*]}"

# --------------------------------------------------------------------------------------------------------------
# the cases, every one launched through tt-run
# --------------------------------------------------------------------------------------------------------------

echo "--- 1. a clean job across hosts: it should just finish, exit 0, nothing left (baseline)"
PROBE_SCENARIO=clean ttrun_job
expect clean "multihost_clean" $?

echo "--- 2. a rank dies on the remote host (P20): its tt-run-rank wrapper stops the job, tt-run returns the rank's"
echo "       137, nothing left on any host"
PROBE_SCENARIO=victim_sigkill ttrun_job
expect torn_down "multihost_remote_rank_death" $? 137

echo "--- 3. a rank hangs on the remote host (P22): at the --timeout tt-run stops the job (SIGTERM to every rank),"
echo "       241, nothing left"
ttrun_opts=(--job-timeout 30)
PROBE_SCENARIO=victim_hang ttrun_job
rc=$?
ttrun_opts=()
expect torn_down "multihost_remote_hang_timeout" $rc 241

echo "--- 4. the daemon on the remote host is killed (P19): the rank there must not outlive it. We wait for this"
echo "       job's rank to come up on the remote host and kill ONLY this job's prted there; the rank's tt-run-rank"
echo "       wrapper sees its daemon die and stops its rank, the job ends non-zero and nothing is left on any host."
echo "       There is no --timeout on purpose: if the teardown does not happen, the outer 'timeout 120' ends the job"
echo "       with 124, and expect rejects that as the failure."
( for _ in $(seq 1 30); do
    remote_sh "$last_host" "pgrep -f '$probe_pat' >/dev/null 2>&1" && break; sleep 1
  done
  kill_this_jobs_prted "$last_host" ) &
inject_pid=$!
PROBE_SCENARIO=victim_hang ttrun_job
rc=$?
# The injector's own exit status decides whether the fault happened: a job that failed for another reason, with no
# daemon killed, must not pass as a daemon-death teardown.
if wait "$inject_pid"; then
  expect torn_down "multihost_remote_daemon_death" $rc
else
  echo "::error::  FAIL  multihost_remote_daemon_death  (the daemon-death fault was not injected on $last_host; the job's exit $rc says nothing)"
  failures=$((failures + 1)); kill_stragglers
fi

echo "--- 5. an interrupt at tt-run is forwarded to EVERY rank (P7), remote hosts included, as a catchable signal the"
echo "       rank handles — NOT a direct kill. On SIGINT tt-run sends SIGTERM to every rank through PRRTE job control;"
echo "       in all_hang each rank prints 'caught signal 15' from its handler and exits. We require that marker from"
echo "       all $num_hosts ranks (so a remote rank got it too) and nothing left. A killed rank never prints it."
sig_log="$(mktemp)"
bound=()
# exec in the background subshell, so $! is tt-run's own pid (a backgrounded function would be a subshell's)
( export PROBE_SCENARIO=all_hang; exec_ttrun=1 ttrun_job ) >"$sig_log" 2>&1 &
ttrun_pid=$!
# every rank has installed its SIGTERM handler first: all_hang prints its first heartbeat right after (the processes
# alone exist before that, and a SIGTERM then kills a rank on the default action)
for _ in $(seq 1 60); do
  [ "$(grep "all_hang heartbeat" "$sig_log" 2>/dev/null | grep -o "probe r=[0-9]*" | sort -u | wc -l)" -ge "$num_hosts" ] && break
  sleep 1
done
kill -INT "$ttrun_pid" 2>/dev/null
for _ in $(seq 1 60); do kill -0 "$ttrun_pid" 2>/dev/null || break; sleep 1; done
kill -9 "$ttrun_pid" 2>/dev/null || true
wait "$ttrun_pid" 2>/dev/null; sig_rc=$?
caught=$(grep -c "caught signal 15" "$sig_log" 2>/dev/null)  # grep -c prints 0 itself (and exits 1) on no match
caught=${caught:-0}
sig_alive=$(settled_census)
grep "caught signal" "$sig_log" 2>/dev/null | sed 's/^/    /'
if [ "$caught" -eq "$num_hosts" ] && [ "$sig_alive" = 0 ] && [ "$sig_rc" -eq 130 ]; then
  echo "  PASS  multihost_interrupt_forwarded_to_ranks  ($caught/$num_hosts ranks caught SIGTERM, nothing left; exit $sig_rc)"
else
  echo "::error::  FAIL  multihost_interrupt_forwarded_to_ranks  (caught SIGTERM=$caught/$num_hosts, alive=$sig_alive, exit $sig_rc, expected 130 — a rank was killed without receiving SIGTERM, a leftover remains, or tt-run did not end the job)"
  echo "---- tt-run output ----"; tail -40 "$sig_log"
  failures=$((failures + 1)); kill_stragglers
fi
rm -f "$sig_log"

echo "--- 6. the same interrupt while Phase 1 (new mode, --mesh-graph-descriptor --hosts) runs across the hosts: Phase 1"
echo "       goes through the same launcher as Phase 2, its ranks in tt-run-rank, its TCP interface chosen the same way."
echo "       Here generate_rank_bindings is the probe (a stand-in tree on every host); every Phase 1 rank must catch the"
echo "       SIGTERM, tt-run returns 130 and Phase 2 never starts."
tree="$(dirname "$probe")/tree"  # under the probe's directory: removed with it on every host
repo="${TT_METAL_HOME:-$(pwd)}"
tt_run_rank="$repo/build/tools/scaleout/tt-run-rank"
tt_run_guard="$repo/build/tools/scaleout/tt-run-guard"
p1_log="$(mktemp)"
if [ ! -x "$tt_run_rank" ] || [ ! -x "$tt_run_guard" ]; then
  echo "::error::  FAIL  multihost_phase1_interrupt  (tt-run-rank and tt-run-guard are required)"; failures=$((failures + 1))
else
  grb="$(mktemp)"; printf '#!/bin/sh\nexec env PROBE_SCENARIO=all_hang PROBE_VICTIM=%d PROBE_NP=%d "%s"\n' "$victim_rank" "$num_hosts" "$probe" >"$grb"
  # tt-run looks generate_rank_bindings up on the launch host (CI's runner is not one of the hosts), the ranks on theirs
  mkdir -p "$tree/build/tools/scaleout" && ln -sfn "$repo/tt_metal" "$tree/tt_metal" && ln -sfn "$repo/tests" "$tree/tests" \
    && cp -f "$grb" "$tree/build/tools/scaleout/generate_rank_bindings" && chmod +x "$tree/build/tools/scaleout/generate_rank_bindings" \
    && cp -f "$tt_run_rank" "$tt_run_guard" "$tree/build/tools/scaleout/" \
    || { echo "::error::could not build the Phase 1 tree on the launch host"; exit 1; }
  for host in $(host_names); do
    remote_sh "$host" "mkdir -p '$tree/build/tools/scaleout' && ln -sfn '$repo/tt_metal' '$tree/tt_metal' && ln -sfn '$repo/tests' '$tree/tests'" \
      && stage_file "$host" "$grb" "$tree/build/tools/scaleout/generate_rank_bindings" \
      && stage_file "$host" "$tt_run_rank" "$tree/build/tools/scaleout/tt-run-rank" \
      || { echo "::error::could not stage the Phase 1 tree on $host"; exit 1; }
  done
  rm -f "$grb"
  ( cd "$tree" && export TT_METAL_HOME="$tree"
    exec "${ttrun_cmd[@]}" --mesh-graph-descriptor "$repo/tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto" \
      --hosts "$hosts" --force-rediscovery \
      --mpi-args "--oversubscribe --bind-to none --tag-output" /bin/true ) >"$p1_log" 2>&1 &
  p1_pid=$!
  for _ in $(seq 1 90); do
    [ "$(grep "all_hang heartbeat" "$p1_log" 2>/dev/null | grep -o "probe r=[0-9]*" | sort -u | wc -l)" -ge "$num_hosts" ] && break
    kill -0 "$p1_pid" 2>/dev/null || break
    sleep 1
  done
  kill -INT "$p1_pid" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$p1_pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$p1_pid" 2>/dev/null || true
  wait "$p1_pid" 2>/dev/null; p1_rc=$?
  p1_caught=$(grep -c "caught signal 15" "$p1_log" 2>/dev/null); p1_caught=${p1_caught:-0}
  p1_alive=$(settled_census)
  if [ "$p1_caught" -eq "$num_hosts" ] && [ "$p1_alive" = 0 ] && [ "$p1_rc" -eq 130 ] && grep -q "Phase 1: Running generate_rank_bindings" "$p1_log"; then
    echo "  PASS  multihost_phase1_interrupt  ($p1_caught/$num_hosts Phase 1 ranks caught SIGTERM, nothing left; exit $p1_rc)"
  else
    echo "::error::  FAIL  multihost_phase1_interrupt  (caught SIGTERM=$p1_caught/$num_hosts, alive=$p1_alive, exit $p1_rc, expected 130)"
    echo "---- tt-run output ----"; tail -40 "$p1_log"
    failures=$((failures + 1)); kill_stragglers
  fi
fi
rm -f "$p1_log"

# --------------------------------------------------------------------------------------------------------------
kill_stragglers
if [ "$failures" -eq 0 ]; then
  echo "=== teardown multihost: all cases passed"
else
  echo "=== teardown multihost: $failures case(s) FAILED (see ::error:: lines above)"
fi
exit "$failures"
