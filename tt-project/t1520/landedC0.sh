#!/bin/bash
# landedC0.sh MARKER: waits for the detached push of the cleanup commit C0 to end. When it reached ltx-rt, writes its
# sha to C0.landed and sends the `landed:` note; else leaves the push's last lines in C0.push and exits 2.
set -u
T=$(cd "$(dirname "$0")" && pwd); M=$1
LAND=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520-land
n=0
until ttp push --result "$M" > /dev/null 2>&1; do n=$((n + 1)); [ $n -lt 360 ] || exit 4; sleep 30; done
ttp push --result "$M" --pushed > "$T/C0.push" 2>&1 || exit 2
git -C "$LAND" fetch -q origin ltx-rt || exit 3
sha=$(git -C "$LAND" log -1 --format=%H --fixed-strings --grep='the chroma trims lose the output-type check' origin/ltx-rt)
[ -n "$sha" ] || exit 3
echo "$sha" > "$T/C0.landed"
ttp note "landed: ${sha:0:12} (https://github.com/tenstorrent/tt-metal/commit/$sha) minimax_h3: the chroma trims lose the output-type check and test rows that pin nothing; a cleanup of task 1487's trims, no clip changes, no new shape"
