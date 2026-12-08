#!/bin/bash
# gh1487.sh: does GitHub answer from blx04? Reads only. Exit 0 when `git ls-remote` of origin's ltx-rt answers, 1 when not.
cd /home/smarton/fasth3/tt-metal || exit 1
timeout 25 git ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1 && { echo "task 1487: GitHub answers from blx04"; exit 0; }
echo "task 1487: GitHub from blx04 still refuses (git ls-remote of origin)"; exit 1
