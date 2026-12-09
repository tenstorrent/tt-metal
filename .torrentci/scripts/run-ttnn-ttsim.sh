#!/usr/bin/env bash
# Run a ttnn test command under the ttsim simulator.
#
# The simulator is 10 to 50 times slower than hardware, so the per-test
# `--timeout N` is stripped (the job timeout is the backstop) and the command
# runs under xdist with the architecture's skip list from
# tests/pipeline_reorg/ttsim-skip-list.yaml. A worker crash only reports
# "worker crashed", so a failed run is repeated serially on the failed tests
# for a readable diagnosis, and the job still fails.
#
# Usage: run-ttnn-ttsim.sh <wormhole_b0|blackhole|quasar> <command>
set -uo pipefail

arch="${1:?usage: run-ttnn-ttsim.sh <arch> <command>}"
cmd="${2:?usage: run-ttnn-ttsim.sh <arch> <command>}"

deselect="$(
    ARCH="$arch" python3 -c '
import os, yaml
skips = yaml.safe_load(open("tests/pipeline_reorg/ttsim-skip-list.yaml")) or {}
arch = os.environ["ARCH"]
ids = skips.get(arch) or []
bad = [p for p in ids if not isinstance(p, str)]
if bad:
    raise SystemExit(f"{arch} skip-list entries are not strings (quote ids that end in \x27:\x27): {bad}")
print(" ".join("--deselect=" + p for p in ids))
'
)" || exit 1

cmd="$(printf '%s' "$cmd" | sed -E 's/[[:space:]]+--timeout[[:space:]]+[0-9]+//g')"

export PYTEST_ADDOPTS="-p no:timeout -n 4 $deselect"
if eval "$cmd"; then
    exit 0
fi

echo "Parallel run failed. Re-running failed tests serially for clear diagnostics..."
export PYTEST_ADDOPTS="-p no:timeout $deselect"
eval "$cmd --lf --lfnf=all --tb=long -v" || true
exit 1
