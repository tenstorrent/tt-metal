#!/bin/bash
# task 2065: the landing of the key, model-free. Checks on the land head (11f4a10239ba, in tmp/land), then `ttp push`
# to ltx-rt, then the landed note. State: $Q/land.state (one line per step), logs $Q/land-checks.log, $Q/land-push.log.
set -u
Q=/home/smarton/fasth3/data/t2065
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2065/tmp/land
WANT=11f4a10239ba
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a "$Q/land.state"; }
cd "$W" || exit 2
head=$(git rev-parse --short=12 HEAD)
[ "$head" = "$WANT" ] || { say "refused: land head $head is not $WANT"; exit 2; }
[ -z "$(git status --porcelain)" ] || { say "refused: the land worktree is not clean"; exit 2; }
say "checks start on $head"
ttp checks --target origin/ltx-rt > "$Q/land-checks.log" 2>&1
rc=$?
say "checks rc $rc"
[ "$rc" = 0 ] || exit "$rc"
say "push start"
ttp push > "$Q/land-push.log" 2>&1
rc=$?
say "push rc $rc"
[ "$rc" = 0 ] || exit "$rc"
git fetch -q origin ltx-rt
sha=$(git log origin/ltx-rt -1 --format=%h --abbrev=12 --grep='H3_SOL_SINKS sets whether Sol-Attn keeps the rows')
if [ -n "$sha" ]; then
    say "landed $sha"
    ttp note "landed: $sha H3_SOL_SINKS request key for Sol-Attn's exact front rows (0 / 1; unset keeps the preset's value) + its parse test (https://github.com/tenstorrent/tt-metal/commit/$sha)"
else
    say "push rc 0 but the commit is not on origin/ltx-rt"
    exit 3
fi
