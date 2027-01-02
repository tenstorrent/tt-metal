#!/usr/bin/env bash
#SBATCH --job-name=fabric-rerun
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=06:00:00

set -euo pipefail
cd "${TT_METAL_HOME:-$SLURM_SUBMIT_DIR}"
export TT_METAL_HOME="$PWD"
source "${PYTHON_ENV_DIR:-$PWD/python_env}/bin/activate"
export PYTHONPATH="$PWD/ttnn:$PWD/tools:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == 2 ]] || { echo "Expected a two-node allocation" >&2; exit 1; }
experiment=tests/tt_metal/tt_fabric/fabric_rerun_experiment
python "$experiment/fabric_rerun_experiment.py" "$experiment/fabric_rerun_2host.yaml" \
    --hosts "${nodes[0]},${nodes[1]}" --tcp-interface "${FABRIC_TCP_INTERFACE:-ens5f0np0}" \
    --output "${FABRIC_RESULTS_DIR:-$PWD/build/fabric-rerun}/job-$SLURM_JOB_ID"
