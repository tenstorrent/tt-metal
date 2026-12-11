#!/usr/bin/env bash
# Exercise launcher and DistributedContext teardown locally or across an allocation.
set -uo pipefail

usage() {
    echo "Usage: ${0##*/} [--group all|teardown-sanity-mpi|teardown-sanity-ttmetal|teardown-sanity-docker] [--hosts host1[,host2,...]]"
    echo "Docker group: --image IMAGE --mpi-interface IFACE [--image-build-dir DIR]"
    echo "Defaults to both non-Docker groups and two local ranks. Remote hosts use SSH, or TEARDOWN_REMOTE=srun."
}

group=all
hosts=localhost
image=""
interface=""
build_dir=""
while (($#)); do
    case "$1" in
        --group|--hosts|--image|--mpi-interface|--image-build-dir)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            case $1 in
                --group) group=$2 ;;
                --hosts) hosts=$2 ;;
                --image) image=$2 ;;
                --mpi-interface) interface=$2 ;;
                --image-build-dir) build_dir=$2 ;;
            esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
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

    context_probe="$build_dir/test/tt_metal/distributed/teardown_rank_probe"
    run_case docker_context_recover 3 1 PROBE_SCENARIO=exit1 PROBE_COLL=recover_receive PROBE_ON_ERROR=continue \
        "$wrapper" -- "$context_probe"
    for rank in 0 2; do
        rank_mark "$rank" receive_buffer_released
        rank_mark "$rank" "recover_size=2 rank=$((rank / 2))"
        rank_mark "$rank" coll_barrier_after_shrink_rc=SUCCESS
    done

    run_case docker_context_stop_during_shrink 3 137 PROBE_SCENARIO=sigkill PROBE_COLL=mixed_recovery \
        "$wrapper" --stop-grace 5 -- "$context_probe"
    expect '\[rank 1\] was killed by signal 9'
    rank_mark 0 coll_revoke_and_shrink_enter
    rank_mark 2 peer_recovery_revoked
    expect '"code":503,.*"rank":2[,}]'
    expect '\[rank 0\] teardown initiated: SIGTERM; exiting with code 143'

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
[[ -z $image && -z $interface && -z $build_dir ]] || { usage >&2; exit 2; }
case "$group" in all|teardown-sanity-mpi|teardown-sanity-ttmetal) ;; *) usage >&2; exit 2 ;; esac
if [[ ! $hosts =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(,[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$ ]]; then
    echo "Invalid --hosts list: $hosts" >&2
    exit 2
fi
IFS=, read -r -a host_list <<< "$hosts"
local_name=$(hostname)
local_fqdn=$(hostname -f 2>/dev/null || hostname)
is_local() { [[ $1 == localhost || $1 == 127.0.0.1 || $1 == "$local_name" || $1 == "$local_fqdn" ]]; }
declare -A seen_hosts
for host in "${host_list[@]}"; do
    key=$host
    if is_local "$host"; then key=$local_name; fi
    [[ ! ${seen_hosts[$key]+set} ]] || { echo "Duplicate host: $host" >&2; exit 2; }
    seen_hosts[$key]=1
done

ROOT=${TT_METAL_HOME:-$(dirname "${BASH_SOURCE[0]}")/../../..}
cd "$ROOT" || exit 1
ROOT=$PWD
export TT_METAL_HOME="$ROOT"
REMOTE_USER="${TEARDOWN_REMOTE_USER:-}"
rtarget() { if [ -n "$REMOTE_USER" ]; then printf '%s@%s' "$REMOTE_USER" "$1"; else printf '%s' "$1"; fi; }
# The CI runner holds no host keys for the peers, so a strict check fails before anything runs; the same options as
# setup-multihost-job's own ssh to them.
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)
# A command on a host: ssh, or srun --overlap inside a Slurm allocation (TEARDOWN_REMOTE=srun). remote_sh_stdin
# runs a script read from stdin there.
remote_sh() {
  local host="$1"; shift
  if is_local "$host"; then bash -c "$*"
  elif [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" bash -c "$*"
  else ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 "$(rtarget "$host")" "$*"; fi
}
remote_sh_stdin() {
  local host="$1"; shift
  if is_local "$host"; then env "$@" bash -s
  elif [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" env "$@" bash -s
  else ssh "${SSH_OPTS[@]}" "$(rtarget "$host")" "$* bash -s"; fi
}
# tt-run: an override (the CI lane points it at the PR's ttrun.py), then tt-run on PATH, then the module.
if [ -n "${TEARDOWN_TTRUN:-}" ]; then read -r -a ttrun_cmd <<<"$TEARDOWN_TTRUN"
elif command -v tt-run >/dev/null 2>&1; then ttrun_cmd=(tt-run)
else ttrun_cmd=(python3 -m ttnn.distributed.ttrun); fi
"${ttrun_cmd[@]}" --help >/dev/null 2>&1 || { echo "::error::tt-run is not runnable here: ${ttrun_cmd[*]}"; exit 1; }

# One rank per host, or two ranks sharing the selected host. The context binding has two ranks.
set_placement() {
    local rank=0 host
    if (( ${#rank_hosts[@]} == 1 )); then
        placement="--host ${rank_hosts[0]}:2"
    else
        mkdir -p generated/teardown_sanity || return 1
        rankfile=$(mktemp generated/teardown_sanity/rankfile_XXXXXXXX) || return 1
        for host in "${rank_hosts[@]}"; do
            printf 'rank %d=%s slot=0\n' "$rank" "$host" || return 1
            rank=$((rank + 1))
        done > "$rankfile"
        placement="--rankfile $rankfile"
    fi
}

run_group() { [[ $group == all || $group == "$1" ]]; }
status=0

######################################
# teardown-sanity-mpi — tt-run and the MPI launcher
######################################
if run_group teardown-sanity-mpi; then
(
    rank_hosts=("${host_list[@]}")
    num_hosts=${#host_list[@]}
    num_ranks=$num_hosts
    (( num_ranks >= 2 )) || num_ranks=2
    victim_rank=$((num_ranks - 1))
    last_host=${host_list[-1]}
    rankfile=""
    # SC4 has a separate /tmp on each host. Stage the built probe, or compile it
    # against the worker's libc when the controller binary cannot load there.
    probe_dir=$(mktemp -d) || exit 1
    probe="$probe_dir/teardown_mpi_probe"
    probe_src="$ROOT/tests/tt_metal/distributed/multiprocess/teardown_sanity/sanity_mpi_probe.cpp"
    probe_built="$ROOT/build/test/tt_metal/distributed/teardown_mpi_probe"
    binding=""
    cleanup_launcher() {
      if declare -F kill_stragglers >/dev/null; then kill_stragglers >/dev/null 2>&1; fi
      for host in "${host_list[@]}"; do remote_sh "$host" "rm -rf '$probe_dir'" >/dev/null 2>&1; done
      rm -rf "$probe_dir"
      rm -f "$binding" "$rankfile"
    }
    trap cleanup_launcher EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    set_placement || exit 1
    if [ -x "$probe_built" ]; then
      cp "$probe_built" "$probe" || exit 1
    else
      mpicxx -O1 -o "$probe" "$probe_src" || { echo "::error::the probe did not compile ($probe_src)"; exit 1; }
    fi
    probe_loads="ldd '$probe' 2>&1 | grep -q 'not found' && exit 1 || exit 0"
    # Copy a file to the same path on a host, executable. Written under a temporary name and renamed: on the launch host
    # (or a shared TMPDIR) the destination IS the source, which a direct write would truncate. usage: stage_file host src dest
    stage_file() {
      local host="$1" src="$2" dest="$3"
      if is_local "$host"; then
        [[ "$src" -ef "$dest" ]] || install -m 755 "$src" "$dest"
      elif [ "${TEARDOWN_REMOTE:-ssh}" = srun ]; then
        srun --overlap -N1 -n1 -w "$host" bash -c "cat > '$dest.staging.$$' && chmod +x '$dest.staging.$$' && mv -f '$dest.staging.$$' '$dest'" <"$src"
      else
        scp -q "${SSH_OPTS[@]}" "$src" "$(rtarget "$host"):$dest.staging.$$" \
          && remote_sh "$host" "chmod +x '$dest.staging.$$' && mv -f '$dest.staging.$$' '$dest'"
      fi
    }
    for host in "${host_list[@]}"; do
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

    # A stop that has to be forced is forced within the harness's own `timeout 120`.
    ttrun_cmd+=(--stop-grace 30)

    # One rank per host. tt-run starts one app context per rank, so -np or --map-by node in --mpi-args would multiply
    # the ranks or pile them on the first host; a rankfile places rank r on host r. It sits under the working directory
    # with a plain relative name, which is how tt-run hands it to PRRTE (--map-by rankfile:file=<path>; a ../ path is
    # rejected). Pass fault settings with each workload so remote ranks receive them in every MPI app context.
    binding="$(mktemp --suffix=.yaml)"
    { echo "rank_bindings:"
      for r in $(seq 0 "$victim_rank"); do printf '  - rank: %d\n    mesh_id: 0\n' "$r"; done
      echo 'mesh_graph_desc_path: "tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto"'
    } >"$binding"
    # Shared arguments for each MPI probe invocation. The victim is the last rank.
    probe_cmd=(/usr/bin/env "PROBE_VICTIM=$victim_rank" "PROBE_NP=$num_ranks")
    mpi_launch=("${ttrun_cmd[@]}" --rank-binding "$binding"
                --mpi-args "--mca mpi_ft_enable 1 $placement --oversubscribe --bind-to none --tag-output")

    # How many of this job's ranks are still alive on any host (should be 0 once the job has been torn down). Prints
    # the count on success, or "ERROR" if any host could not be censused — `pgrep -c` prints 0 but EXITS 1 when there
    # is no match, so the remote command ends in `|| true` to keep that a clean 0 (a bare `|| echo 0` would append a
    # second line and break the arithmetic); ssh transport failure (e.g. rc 255) or a non-numeric count is treated as
    # a census failure, not as zero survivors, so "nothing left" is never asserted from a census we could not take.
    ranks_still_alive() {
      local total=0 host n
      for host in "${host_list[@]}"; do
        n=$(remote_sh "$host" "pgrep -cf '$probe_pat' || true" 2>/dev/null)
        if [ $? -ne 0 ] || ! [[ "$n" =~ ^[0-9]+$ ]]; then echo "ERROR"; return 1; fi
        total=$((total + n))
      done
      echo "$total"
    }

    kill_stragglers() {
      local host
      for host in "${host_list[@]}"; do remote_sh "$host" "pkill -9 -f '$probe_pat'" 2>/dev/null || true; done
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

    echo "=== hosts: $hosts  (ranks=$num_ranks, victim = rank $victim_rank on $last_host)  tt-run: ${ttrun_cmd[*]}"

    # Normal completion and failures reported by tt-run.
    timeout 120 "${mpi_launch[@]}" "${probe_cmd[@]}" PROBE_SCENARIO=clean "$probe"
    expect clean multihost_clean "$?"

    timeout 120 "${mpi_launch[@]}" "${probe_cmd[@]}" PROBE_SCENARIO=victim_sigkill "$probe"
    expect torn_down multihost_remote_rank_death "$?" 137

    timeout 120 "${mpi_launch[@]}" --job-timeout 30 "${probe_cmd[@]}" PROBE_SCENARIO=victim_hang "$probe"
    expect torn_down multihost_remote_hang_timeout "$?" 241

    # Kill the daemon that owns this job's worker rank.
    if (( num_hosts > 1 )); then
        ( for _ in $(seq 1 30); do
            remote_sh "$last_host" "pgrep -f '$probe_pat' >/dev/null 2>&1" && break; sleep 1
          done
          kill_this_jobs_prted "$last_host" ) &
        inject_pid=$!
        timeout 120 "${mpi_launch[@]}" "${probe_cmd[@]}" PROBE_SCENARIO=victim_hang "$probe"
        rc=$?
        # The injector's own exit status decides whether the fault happened: a job that failed for another reason, with no
        # daemon killed, must not pass as a daemon-death teardown.
        if wait "$inject_pid"; then
          expect torn_down "multihost_remote_daemon_death" $rc
        else
          echo "::error::  FAIL  multihost_remote_daemon_death  (the daemon-death fault was not injected on $last_host; the job's exit $rc says nothing)"
          failures=$((failures + 1)); kill_stragglers
        fi

    else
        echo "SKIP multihost_remote_daemon_death (requires a second host)"
    fi

    # Interrupt tt-run after every rank has installed its signal handler.
    sig_log="$(mktemp)"
    "${mpi_launch[@]}" "${probe_cmd[@]}" PROBE_SCENARIO=all_hang "$probe" >"$sig_log" 2>&1 &
    ttrun_pid=$!
    # every rank has installed its SIGTERM handler first: all_hang prints its first heartbeat right after (the processes
    # alone exist before that, and a SIGTERM then kills a rank on the default action)
    for _ in $(seq 1 60); do
      [ "$(grep "all_hang heartbeat" "$sig_log" 2>/dev/null | grep -o "probe r=[0-9]*" | sort -u | wc -l)" -ge "$num_ranks" ] && break
      kill -0 "$ttrun_pid" 2>/dev/null || break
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
    if [ "$caught" -eq "$num_ranks" ] && [ "$sig_alive" = 0 ] && [ "$sig_rc" -eq 130 ]; then
      echo "  PASS  multihost_interrupt_forwarded_to_ranks  ($caught/$num_ranks ranks caught SIGTERM, nothing left; exit $sig_rc)"
    else
      echo "::error::  FAIL  multihost_interrupt_forwarded_to_ranks  (caught SIGTERM=$caught/$num_ranks, alive=$sig_alive, exit $sig_rc, expected 130 — a rank was killed without receiving SIGTERM, a leftover remains, or tt-run did not end the job)"
      echo "---- tt-run output ----"; tail -40 "$sig_log"
      failures=$((failures + 1)); kill_stragglers
    fi
    rm -f "$sig_log"

    # Interrupt discovery while generate_rank_bindings runs once on each host.
    tree="$(dirname "$probe")/tree"  # under the probe's directory: removed with it on every host
    repo="${TT_METAL_HOME:-$(pwd)}"
    tt_run_rank="$repo/build/tools/scaleout/tt-run-rank"
    tt_run_guard="$repo/build/tools/scaleout/tt-run-guard"
    p1_log="$(mktemp)"
    if [ ! -x "$tt_run_rank" ] || [ ! -x "$tt_run_guard" ]; then
      echo "::error::  FAIL  multihost_phase1_interrupt  (tt-run-rank and tt-run-guard are required)"; failures=$((failures + 1))
    else
      grb="$(mktemp)"; printf '#!/bin/sh\nexec env PROBE_SCENARIO=all_hang PROBE_VICTIM=%d PROBE_NP=%d "%s"\n' "$victim_rank" "$num_ranks" "$probe" >"$grb"
      # tt-run looks generate_rank_bindings up on the launch host (CI's runner is not one of the hosts), the ranks on theirs
      mkdir -p "$tree/build/tools/scaleout" && ln -sfn "$repo/tt_metal" "$tree/tt_metal" && ln -sfn "$repo/tests" "$tree/tests" \
        && cp -f "$grb" "$tree/build/tools/scaleout/generate_rank_bindings" && chmod +x "$tree/build/tools/scaleout/generate_rank_bindings" \
        && cp -f "$tt_run_rank" "$tt_run_guard" "$tree/build/tools/scaleout/" \
        || { echo "::error::could not build the Phase 1 tree on the launch host"; exit 1; }
      for host in "${host_list[@]}"; do
        remote_sh "$host" "mkdir -p '$tree/build/tools/scaleout' && ln -sfn '$repo/tt_metal' '$tree/tt_metal' && ln -sfn '$repo/tests' '$tree/tests'" \
          && stage_file "$host" "$grb" "$tree/build/tools/scaleout/generate_rank_bindings" \
          && stage_file "$host" "$tt_run_rank" "$tree/build/tools/scaleout/tt-run-rank" \
          || { echo "::error::could not stage the Phase 1 tree on $host"; exit 1; }
      done
      rm -f "$grb"
      ( cd "$tree" && export TT_METAL_HOME="$tree"
        exec "${ttrun_cmd[@]}" --mesh-graph-descriptor "$repo/tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto" \
          --hosts "$hosts" --force-rediscovery \
          --mpi-args "--mca mpi_ft_enable 1 --oversubscribe --bind-to none --tag-output" /bin/true ) >"$p1_log" 2>&1 &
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
) || status=1
fi # teardown-sanity-mpi

######################################
# teardown-sanity-ttmetal — DistributedContext with a mock MeshDevice
######################################
if run_group teardown-sanity-ttmetal; then
(
    rank_hosts=("${host_list[@]:0:2}")
    H0=${rank_hosts[0]}
    H1=${rank_hosts[-1]}
    rankfile=""
    PY="${TT_SANITY_PYTHON:-python3}"
    python_mesh=("$PY" "$ROOT/tests/ttnn/distributed/teardown_sanity/test_teardown_sanity.py" --mesh)
    cpp_probe="$ROOT/build/test/tt_metal/distributed/teardown_rank_probe"
    cpp_mesh=("$cpp_probe" --mesh)
    BINDING="$ROOT/tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml"
    MAPPING="$ROOT/tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_glx_2.5d_torus/dual_glx_2.5d_torus_cluster_desc_mapping.yaml"

    [[ -r "$MAPPING" ]] || { echo "Missing mock descriptor: $MAPPING" >&2; exit 1; }
    set_placement || exit 1
    TCP_IF_ARGS=()
    [ -n "${TT_SANITY_TCP_INTERFACE:-}" ] && TCP_IF_ARGS=(--tcp-interface "$TT_SANITY_TCP_INTERFACE")
    PIDDIR=$(mktemp -d /tmp/teardown_ctx_XXXXXXXX) || exit 1
    trap 'for h in "${rank_hosts[@]}"; do remote_sh "$h" "rm -rf $PIDDIR"; done; rm -rf "$PIDDIR"; rm -f "$rankfile"' EXIT
    rank_hostnames=()
    for host in "${rank_hosts[@]}"; do
      remote_sh "$host" "test -x '$cpp_probe'" || { echo "Missing native mesh test on $host: $cpp_probe" >&2; exit 1; }
    done
    for host in "$H0" "$H1"; do
      kernel_name=$(remote_sh "$host" hostname) || exit 1
      rank_hostnames+=("$kernel_name")
    done
    context_launch=("${ttrun_cmd[@]}" --rank-binding "$BINDING"
                    --mock-cluster-rank-binding "$MAPPING" "${TCP_IF_ARGS[@]}"
                    --mpi-args "--mca mpi_ft_enable 1 --allow-run-as-root --oversubscribe $placement")

    FAIL=0
    LOG=""
    signal_context_job() {
      local tt=$1 action=$2 pid i
      for ((i=0; i<180; i++)); do
        kill -0 "$tt" 2>/dev/null || return 1
        if remote_sh "$H0" "test -e $PIDDIR/rank_0.coll_ready" &&
           remote_sh "$H1" "test -e $PIDDIR/rank_1.coll_ready"; then
          sleep 3  # The marker is written immediately before entering the collective.
          if [[ $action == rank1:TERM ]]; then
            remote_sh "$H1" "kill -TERM \$(cat $PIDDIR/rank_1.pid)"
            return
          fi
          pid=$(pgrep -P "$tt") || return 1  # tt-run is the child of timeout
          case "$action" in
            INT|TERM) kill -s "$action" "$pid" ;;
            INT+INT) kill -INT "$pid" && sleep 3 && kill -INT "$pid" ;;
          esac
          return
        fi
        sleep 1
      done
      return 1
    }

    run_context() {
      local action=$1
      shift
      LOG="$(mktemp)"
      for host in "${rank_hosts[@]}"; do
        remote_sh "$host" "rm -rf $PIDDIR && mkdir -p $PIDDIR" || exit 1
      done
      local option
      local settings=("PROBE_PIDDIR=$PIDDIR")
      for option in PROBE_SCENARIO PROBE_PHASE PROBE_COLL PROBE_VICTIM PROBE_SLOW_S; do
        if [[ -v $option ]]; then settings+=("$option=${!option}"); fi
      done
      timeout 240 "${context_launch[@]}" /usr/bin/env "${settings[@]}" "$@" >"$LOG" 2>&1 &
      local tt=$!
      if [[ $action != none ]] && ! signal_context_job "$tt" "$action"; then
        echo "::error::Could not deliver $action after both ranks reached the collective"
        FAIL=1
      fi
      wait "$tt"
      RC=$?
      sleep 2
    }

    leftover_pids() {
      remote_sh "$1" "for file in $PIDDIR/rank_*.pid; do
        [ -r \"\$file\" ] || continue
        pid=\$(cat \"\$file\")
        case \"\$pid\" in ''|*[!0-9]*) continue;; esac
        if grep -zFxq 'PROBE_PIDDIR=$PIDDIR' /proc/\"\$pid\"/environ 2>/dev/null; then
          echo \"\$pid\"
        elif [ \"\$?\" -gt 1 ] && [ -d /proc/\"\$pid\" ]; then
          exit 1
        fi
      done"
    }

    leftovers() {
      local n=0 pids pid h
      for h in "${rank_hosts[@]}"; do
        pids=$(leftover_pids "$h") || return 1
        for pid in $pids; do n=$((n + 1)); done
      done
      echo "$n"
    }

    # check NAME EXIT RANKS ["rank reason" from the wrapper] [additional log pattern]
    check() {
      local name="$1" want="$2" closed="$3" stop="${4:-}" extra="${5:-}" why="" left
      [ "$RC" -eq "$want" ] || why="exit $RC, expected $want"
      for r in $closed; do
        grep -aq "\[rank $r\] teardown initiated: " "$LOG" || why="${why:+$why; }rank $r did not go through teardown"
      done
      if [[ -n "$stop" ]]; then
        local rank=${stop%% *} reason=${stop#* } origin
        origin=${rank_hostnames[$rank]}
        if [[ -z "$origin" ]] || ! grep -aF "[rank $rank] " "$LOG" | grep -F "$reason" | grep -F "(on $origin, pid " | grep -F "the job goes on (exit $want)" >/dev/null; then
          why="${why:+$why; }missing peer-failure report from rank $rank on $origin: $reason"
        fi
      fi
      if [ -n "$extra" ] && ! grep -aqE "$extra" "$LOG"; then why="${why:+$why; }log lacks /$extra/"; fi
      if ! left=$(leftovers); then
        why="${why:+$why; }could not check for leftover ranks on both hosts"
      elif [ "$left" -ne 0 ]; then
        why="${why:+$why; }$left probe rank(s) left on the hosts"
      fi
      if [ -z "$why" ]; then
        echo "PASS  $name  (exit $RC; tore down: ${closed:-none}; nothing left)"
      else
        echo "::error::FAIL  $name  ($why)"; FAIL=1
        grep -aE "the job goes on|requested job-wide STOP|teardown initiated|\[tt-run\]|Error" "$LOG" | tail -20 | sed 's/^/    /'
        local h pid
        for h in "${rank_hosts[@]}"; do
          for pid in $(leftover_pids "$h"); do
            remote_sh "$h" "kill -KILL $pid" >/dev/null 2>&1 || true
          done
        done
      fi
      grep -aE "the job goes on|requested job-wide STOP|job end:" "$LOG" | sed -E 's/^.*(\[rank [0-9]+\]|\[tt-run\] job end)/\1/' | sed 's/^/      /'
      rm -f "$LOG"
    }

    echo "=== rank 0 on $H0, rank 1 on $H1; tt-run=${ttrun_cmd[*]}"

    # Healthy completion.
    run_context none "${cpp_mesh[@]}"
    check "clean" 0 "" "" "outcome=clean exit=0"

    # Signals at the launcher and at rank 1 while a collective is pending.
    PROBE_COLL=send_no_recv run_context INT "${cpp_mesh[@]}"
    check "ctrl_c_at_ttrun" 130 "0 1" "" "outcome=stopped exit=130"

    PROBE_COLL=send_no_recv run_context TERM "${cpp_mesh[@]}"
    check "sigterm_at_ttrun" 143 "0 1" "" "outcome=stopped exit=143"

    PROBE_COLL=send_no_recv run_context rank1:TERM "${cpp_mesh[@]}"
    check "sigterm_to_remote_rank" 143 "0 1" "1 exited with code 143"

    # Python failures and fatal signals at rank 1.
    PROBE_SCENARIO=exit1 run_context none "${python_mesh[@]}"
    check "sys_exit_1_on_remote_rank" 1 "0 1" "1 Python exception SystemExit: 1"

    PROBE_SCENARIO=raise run_context none "${python_mesh[@]}"
    check "exception_on_remote_rank" 1 "0 1" "1 Python exception RuntimeError"

    PROBE_SCENARIO=sigkill run_context none "${cpp_mesh[@]}"
    check "remote_rank_sigkilled" 137 "0" "1 killed by signal 9"

    PROBE_SCENARIO=segv run_context none "${cpp_mesh[@]}"
    check "remote_rank_segfault" 139 "0" "1 killed by signal 11"

    PROBE_SCENARIO=ignore_sigterm PROBE_COLL=barrier run_context INT+INT "${cpp_mesh[@]}"
    check "remote_rank_stuck_second_ctrl_c" 130 "0" "" "job forced down.*second SIGINT"

    # a peer hangs in a collective on the remote host: the operation timeout (P16) stops the job from rank 0
    PROBE_COLL=allgather_skip run_context none "${cpp_mesh[@]}" --operation-timeout 15
    check "remote_rank_hangs_operation_timeout" 1 "0 1" "0 all_gather did not complete"

    [ "$FAIL" -eq 0 ] && echo "=== teardown context multihost: all cases passed" || echo "=== teardown context multihost: FAILURES above"
    exit "$FAIL"
) || status=1
fi # teardown-sanity-ttmetal

exit "$status"
