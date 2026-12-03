#!/bin/bash
# finish1180.sh: task #1180's last step, run model-free by the daemon once the VBench list vb1180 has ended
# (rc 0 or not): the page gets the VBench rows that exist and the final hand-off is written to $TTP_RESULT.
# Renders nothing, starts no scoring and touches no device; safe to run twice.
set -euo pipefail
ROOT=/home/smarton/fasth3/tt-metal
cd "$ROOT"
LANDING='Landed on ltx-rt about 18:44 PST 12-02 as commit b6a77fd244e6 (https://github.com/tenstorrent/tt-metal/commit/b6a77fd244e658b1e9f53b40cd31b5b95cfa887f): the entry is out, a reference job of this file at 4 forwards runs dddd by default; H3_SOL_ATTN=1 on the request brings ddds back.'
DEFJOB='Default-path check: blx04 broker job 317 (18:18-18:38 PST 12-02) on tree b6a77fd244e6 with no Sol switch set ran pattern dddd (requested Sol None, Sol schedule None, warm forwards 2.28 s each) and gave crc32 b3c52f3d, the same picture as the all-dense arm B of seed 42.'
python3 -I tt-project/t1180/reads1180.py "$LANDING" "$DEFJOB"
tt-project/harness/bin/fasth3-cpu "$ROOT/python_env/bin/python" -I tt-project/t1180/post1180.py page
python3 -I tt-project/t1180/final1180.py
