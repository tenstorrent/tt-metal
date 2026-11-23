#!/usr/bin/env bash
# t745: open the draft PR to main from this task's branch through the workstation queue.
# The same call again returns the workstation's answer (exit 75 while queued); it queues nothing twice.
set -u
R=/home/smarton/fasth3/tt-metal
body=$(sed 's/from an earlier run on the same box:/from an earlier run on the same box (5-step schedule, 4 timed steps):/' "$R/tt-project/t730/pr-body.md")
exec "$R/tt-project/harness/bin/ttp" gh-queue run -- pr create --draft --repo tenstorrent/tt-metal --base main \
    --head ttp/t745-continue-730-draft-pr-to-main-h3-ring-ma \
    --title 'MiniMax H3: opt-in math fidelity flag for the ring-attention matmuls' --body "$body"
