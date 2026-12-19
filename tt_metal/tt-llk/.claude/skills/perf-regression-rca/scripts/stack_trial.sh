#!/bin/bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# stack_trial.sh [--yes] <tag> <sha0> <sha1> [<sha2> ...]
# Measure every commit of a PR stack against the one before it with the LLK perf gate.
# sha0 = the head of the first PR you do NOT judge (or the main commit the stack sits on); list
# the SHAs from the bottom of the stack up. Run it in a clone of the repo with push rights and an
# authorized gh.
# Without --yes it only prints what it would do. With --yes it pushes perf-trial/<tag>/c0..cN to
# $REMOTE (default origin) and opens draft PRs c1<-c0, c2<-c1, ... on $REPO (default
# tenstorrent/tt-metal) with the label llk-perf-gate. Each PR's gate run then compares exactly one
# stack step and costs one Wormhole and one Blackhole gate run: get the user's confirmation first.
# Clean up when the case is done: gh pr close -R $REPO --delete-branch <pr> for each trial PR.
set -euo pipefail
run=echo
[ "${1:-}" = --yes ] && { run=; shift; }
[ $# -ge 3 ] || { sed -n '6,15p' "$0" >&2; exit 2; }
repo=${REPO:-tenstorrent/tt-metal} remote=${REMOTE:-origin}
tag=$1; shift
shas=()
for s in "$@"; do shas+=("$(git rev-parse --verify "$s^{commit}")"); done
for ((i = 1; i < ${#shas[@]}; i++)); do
  git merge-base --is-ancestor "${shas[i-1]}" "${shas[i]}" ||
    { echo "stack_trial: ${shas[i-1]:0:11} is not an ancestor of ${shas[i]:0:11}" >&2; exit 2; }
done
for ((i = 0; i < ${#shas[@]}; i++)); do
  sha=${shas[i]}
  $run git push -q "$remote" "$sha:refs/heads/perf-trial/$tag/c$i"
  if ((i > 0)); then
    $run gh pr create -R "$repo" --draft --base "perf-trial/$tag/c$((i-1))" --head "perf-trial/$tag/c$i" \
      --title "[perf-trial] $tag step $i: ${sha:0:11} vs its parent (do not merge)" \
      --body "Perf trial, do not review or merge. The LLK perf gate measures only the change from the base branch commit to ${sha:0:11}." \
      --label llk-perf-gate
  fi
done
if [ -n "$run" ]; then echo "(dry run: add --yes to push and open the PRs)"; fi
