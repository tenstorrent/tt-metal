#!/usr/bin/env bash
# Task #1089: the ONE Tier 1 minimax-h3 dispatch on draft PR 66703's head (third of 3 allowed).
# First issued 04:07 PST 2026-12-01 (exit 75: queued for the workstation). This script repeats that
# same call, which only returns the workstation's answer (kept 24 h; a repeat never posts twice
# inside that time). Never run it after 04:07 PST 2026-12-02, and never write a different call.
set -u
END=1796213220   # 04:07 PST 2026-12-02: the kept answer may be gone after this, so a repeat could post again
if [ "$(date +%s)" -ge "$END" ]; then
  echo "t1089-dispatch: past the 24 h answer window; not repeating the call"; exit 2
fi
cd /home/smarton/fasth3/tt-metal || exit 2
exec tt-project/harness/bin/ttp gh-queue run -- workflow run models-t1-unit-tests.yaml \
  -R tenstorrent/tt-metal --ref ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap -f model=minimax-h3
