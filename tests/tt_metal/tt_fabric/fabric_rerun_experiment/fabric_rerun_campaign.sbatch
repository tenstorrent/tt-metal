#!/usr/bin/env bash
#SBATCH --job-name=fabric-rerun-campaign
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
# The two-host campaign (fabric_rerun_campaign.yaml) on the allocated cabled pair, in ring order as allocated.
# No reset is issued, before or after. FABRIC_CAMPAIGN_ARGS adds driver flags (--cells ..., --include-failures);
# set it in the shell before `sbatch --export=ALL,...`, not inside --export, whose list splits on the commas.
set -uo pipefail
cd "${TT_METAL_HOME:-$SLURM_SUBMIT_DIR}"
export TT_METAL_HOME="$PWD"
export PATH="${TT_METAL_HOME}/build/tools/scaleout:${MPI_HOME:-/opt/openmpi-v5.0.7-ulfm}/bin:$PATH"
source "${PYTHON_ENV_DIR:?set PYTHON_ENV_DIR to a venv with ttnn deps and tt-exalens}/bin/activate"
export PYTHONPATH="$PWD/ttnn:$PWD/tools:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# PRRTE/PMIx session directories must not be on NFS (PMIx's shared-memory backing file fails to open there and
# MPI_Init segfaults): node-local /tmp, or /dev/shm when /tmp is short of space.
if [[ $(df -Pk /tmp | awk 'NR==2{print $4}') -gt 2000000 ]]; then export TMPDIR=/tmp/rsong-fabric-rerun; else export TMPDIR=/dev/shm/rsong-fabric-rerun; fi
mkdir -p "$TMPDIR"; echo "TMPDIR=$TMPDIR ($(df -Ph "$TMPDIR" | awk 'NR==2{print $4}') free)"
# The kernel cache is node-local too: both ranks build the same kernel directories, and on a shared NFS cache one
# host's rebuild leaves the other with a stale file handle on a generated header (job 260583).
export TT_METAL_CACHE="${TT_METAL_CACHE:-$TMPDIR/kernel-cache}"; mkdir -p "$TT_METAL_CACHE"; echo "kernel cache $TT_METAL_CACHE: $(find "$TT_METAL_CACHE" -maxdepth 3 -type d 2>/dev/null | wc -l) dirs from earlier jobs"
for v in $(env | grep -o "^\(OMPI_MCA\|PRTE_MCA\|PMIX_MCA\)[A-Za-z0-9_]*" | sort -u); do unset "$v"; done
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == 2 ]] || { echo "Expected a two-node allocation" >&2; exit 1; }
E=tests/tt_metal/tt_fabric/fabric_rerun_experiment
OUT="${FABRIC_RESULTS_DIR:-/data/rsong/jobs/fabric_rerun}/job-$SLURM_JOB_ID"
echo "hosts ${nodes[*]} out $OUT commit $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
# A node that is "idle" to Slurm can still hold its devices: a leftover docker container with the devices
# mounted (an inference server left up) or a stuck process holds the KMD locks from another namespace and the
# validation's port-down hangs on them. Wait for such a node to clear (another user's job finishing), then refuse
# it instead of burning the validation's 300 s timeouts on it. A container without the devices is not a holder.
precheck='h=$(hostname); n=$(ls /dev/tenstorrent | wc -l); own=$(for p in $(find /proc/[0-9]*/fd -maxdepth 1 -lname "/dev/tenstorrent*" -printf "%h\n" 2>/dev/null | sed "s#/proc/##;s#/fd##" | sort -u); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" != tt_telemetry_se ] && echo -n "$p:$c "; done); ctr=$(for c in $(docker ps -q 2>/dev/null); do docker inspect --format "{{.Config.Image}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}{{range .Mounts}}{{.Source}} {{end}}" $c 2>/dev/null | grep tenstorrent | cut -d" " -f1; done | sort -u | tr "\n" ";"); echo "$h: $n devices; foreign holders: ${own:-none}; device containers: ${ctr:-none}"; [ -z "$own" ] && [ -z "$ctr" ]'
for attempt in $(seq 1 "${FABRIC_PRECHECK_TRIES:-20}"); do
    if srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c "$precheck"; then break; fi
    [[ $attempt -lt "${FABRIC_PRECHECK_TRIES:-20}" ]] || { echo "a node of the pair is not free (see above): refusing to run"; exit 6; }
    echo "a node of the pair is not free; waiting 60 s ($attempt)"; sleep 60
done
echo "=== cluster validation before anything (recover-hosts: reset + validation of both hosts) $(date -u +%FT%TZ)"
mkdir -p "$OUT"
# Twice, a minute apart: a Slurm controller hiccup makes PRRTE's process starter refuse ("detected Slurm version 0.0")
# and the helper fails without touching the hardware.
for attempt in 1 2; do
    HOSTS="${nodes[0]},${nodes[1]}" bash -ic "${FABRIC_VALIDATE_COMMAND:-recover-hosts}" > "$OUT/validate-initial.log" 2>&1; vrc=$?
    if [[ $vrc -eq 0 ]] && ! grep -qE "Unhealthy|FAULTY LINKS" "$OUT/validate-initial.log"; then break; fi
    echo "initial validation failed (rc=$vrc, attempt $attempt): see $OUT/validate-initial.log"; tail -5 "$OUT/validate-initial.log"
    [[ $attempt -eq 1 ]] && { cp "$OUT/validate-initial.log" "$OUT/validate-initial-attempt1.log"; sleep 60; } || exit 3
done
echo "initial validation passed"; grep -E "Healthy links|Success Rate|All Detected Links are healthy" "$OUT/validate-initial.log" | tail -3
echo "=== W0: intermesh links as the cluster reports them"
tt-run --mesh-graph-descriptor "$E/../custom_mesh_descriptors/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto" \
    --hosts "${nodes[0]},${nodes[1]}" --tcp-interface "${FABRIC_TCP_INTERFACE:-ens5f0np0}" --job-timeout 600 \
    ./build/test/tt_metal/tt_fabric/test_system_health --gtest_filter=Cluster.ReportIntermeshLinks 2>&1 | tail -40
echo "=== campaign"
python "$E/fabric_rerun_campaign.py" "$E/fabric_rerun_campaign.yaml" --validate-command "${FABRIC_VALIDATE_COMMAND:-recover-hosts}" \
    --hosts "${nodes[0]},${nodes[1]}" --tcp-interface "${FABRIC_TCP_INTERFACE:-ens5f0np0}" \
    --output "$OUT/campaign" --skip-first-validation ${FABRIC_CAMPAIGN_ARGS:-}
rc=$?
echo "=== campaign rc=$rc $(date -u +%FT%TZ)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c 'echo "$(hostname): holders after: $(fuser /dev/tenstorrent/* 2>/dev/null | tr -s " " | cut -c1-60); procs: $(pgrep -u $USER -a "tt-run-rank|prted|fabric_unit_tests|test_tt_fabric|dual_host_prob[e]" | cut -c1-80 | tr "\n" ";")"'
exit $rc
