#!/bin/bash
# t1482: exit 0 once GitHub answers this host's ssh for tt-metal (a read-only ls-remote), 1 while it refuses or hangs.
timeout 40 git -C /home/smarton/fasth3/tt-metal ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1 \
  && { echo "task 1482: GitHub ssh from blx04 works"; exit 0; }
echo "task 1482: waiting on GitHub ssh from blx04 (git ls-remote origin is refused)"; exit 1
