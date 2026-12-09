#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
#
# Mock warm vs up-front collect on one board (see warm_cmp.py). Builds both branches on the node, then runs the
# matrix. Pick the board on the command line, for example:
#   REPO=/path/to/tt-metal sbatch -p <partition> -w <node> tests/scripts/warm_cmp/warm_cmp.sbatch
# Knobs (environment): REPO (a tt-metal checkout on the node, required), WORK, OURS_REF, LLK_REF, SETS, ROUNDS,
# SKIP_BUILD=1, WARM_CMP_ARGS (more warm_cmp.py run flags).
#SBATCH --job-name=warm-cmp
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=warm_cmp_%j.out

set -euo pipefail
REPO=${REPO:?set REPO to a tt-metal checkout on the node}
WORK=${WORK:-/localdev/$USER/warm_cmp}
OURS_REF=${OURS_REF:-astancov/warm-cmp-mock}
LLK_REF=${LLK_REF:-astancov/warm-cmp-llk}
SETS=${SETS:-ccl_smoke,distributed_ln}
ROUNDS=${ROUNDS:-2}
OUT=$WORK/out_${SLURM_JOB_ID:-manual}_$(date +%m%d_%H%M)

mkdir -p "$WORK"
git -C "$REPO" fetch origin "$OURS_REF" "$LLK_REF"
for side in ours llk; do
    ref=$([ $side = ours ] && echo "$OURS_REF" || echo "$LLK_REF")
    wt=$WORK/$side
    if [ ! -d "$wt" ]; then
        git -C "$REPO" worktree add --detach "$wt" "origin/$ref"
    else
        git -C "$wt" checkout --detach "origin/$ref"
    fi
    echo "$side: $(git -C "$wt" log -1 --format='%h %s')"
    if [ "${SKIP_BUILD:-0}" != 1 ]; then
        # tt_ops_code_gen (llk_helper_library) is private and neither the build nor the tests use it: skip it, or a
        # failed clone stops the update halfway with the other submodules at the wrong commits.
        (cd "$wt" && git submodule update --init --recursive -- \
            $(git config -f .gitmodules --get-regexp '\.path$' | awk '$2 !~ /tt_ops_code_gen/ {print $2}') &&
            ./build_metal.sh)
        [ -x "$wt/python_env/bin/python" ] || (cd "$wt" && env -u PYTHON_ENV_DIR ./create_venv.sh)
    fi
done

python3 "$WORK/ours/tests/scripts/warm_cmp/warm_cmp.py" run --ours "$WORK/ours" --llk "$WORK/llk" --out "$OUT" \
    --sets "$SETS" --rounds "$ROUNDS" ${WARM_CMP_ARGS:-}
echo "results: $OUT/results.jsonl $OUT/summary.html (the run directories hold board identifiers; share only these two)"
