#!/bin/bash
# task 1457: exit 0 once GitHub answers blx04's ssh for tt-metal (read-only ls-remote), 1 while it refuses.
timeout 40 git -C /home/smarton/fasth3/tt-metal ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1 \
  && { echo "GitHub ssh from blx04 works"; exit 0; }
echo "waiting on GitHub ssh from blx04 (git ls-remote origin is refused)"; exit 1
