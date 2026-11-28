#!/bin/bash
# Task 822's on_pass_cmd, run by the daemon once `landed:#880` passes. #822's three commits (and the four of
# ttp/t772-sol-land below them) are in #880's branch, so they land with it. This checks the top one, 6c2990900b6,
# is on ltx-rt (`ttp landed` also accepts a rebased copy) and writes the done hand-off from done.json.
# Reads only; safe to run twice. T822_REF names another ref for a dry run.
root=/home/smarton/fasth3/tt-metal
ref=${T822_REF:-origin/ltx-rt}
cd "$root" || exit 1
out=$(tt-project/harness/bin/ttp landed 6c2990900b6 --onto "$ref" 2>&1)
rc=$?
echo "t822: $out"
if [ "$rc" -ne 0 ]; then
    echo "t822: #880 is recorded as landed but 6c2990900b6 is not on $ref: a run must read the landing head"
    exit 1
fi
head=$(git rev-parse --short=11 "$ref") || exit 1
if [ -n "${TTP_RESULT:-}" ]; then
    sed "s|@HEAD@|$head|g" tt-project/t822/done.json > "$TTP_RESULT.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" || exit 1
    echo "t822: done hand-off written for $ref $head"
else
    echo "t822: on $ref $head; TTP_RESULT is not set, so no hand-off was written"
fi
