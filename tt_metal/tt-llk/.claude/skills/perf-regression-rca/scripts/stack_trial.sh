#!/bin/bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# stack_trial.sh <tag> <sha0> <sha1> [<sha2> ...]
# Measure every commit of a PR stack against the one before it with the LLK perf gate.
# sha0 = the head of the first PR you do NOT judge (or the main commit the stack sits on).
# Pushes perf-trial/<tag>/c0..cN at the given SHAs and opens draft PRs c1<-c0, c2<-c1, ... with
# the label llk-perf-gate. Each PR's gate run then compares exactly one stack step.
# Close the PRs and delete the branches when the analysis is done.
set -euo pipefail
tag=$1; shift
repo=tenstorrent/tt-metal
i=0; prev=""
for s in "$@"; do
  sha=$(git rev-parse "$s")
  git push -q origin "$sha:refs/heads/perf-trial/$tag/c$i" 2>/dev/null || git push origin "$sha:refs/heads/perf-trial/$tag/c$i"
  if [ -n "$prev" ]; then
    gh pr create -R $repo --draft --base "perf-trial/$tag/$prev" --head "perf-trial/$tag/c$i" \
      --title "[perf-trial] $tag step $i: ${sha:0:11} vs its parent (do not merge)" \
      --body "Perf trial, do not review or merge. The LLK perf gate measures only the change from the base branch commit to ${sha:0:11}." \
      --label llk-perf-gate
  fi
  prev=c$i; i=$((i+1))
done
