#!/usr/bin/env bash
# t730: publish the PR branch and open the draft PR through the workstation queue.
# Each call returns its answer once the workstation ran it (exit 75 while queued). Run from the project root.
set -u
B=ttp/t730-minimax-h3-ring-sdpa-fidelity-flag
W=tt-project/worktrees/t731-main
(cd "$W" && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --publish "$B"); echo "publish rc=$?"
tt-project/harness/bin/ttp gh-queue run -- pr create --draft --repo tenstorrent/tt-metal --base main --head "$B" \
    --title 'MiniMax H3: opt-in math fidelity flag for the ring-attention matmuls' \
    --body "$(cat tt-project/t730/pr-body.md)"; echo "pr create rc=$?"
