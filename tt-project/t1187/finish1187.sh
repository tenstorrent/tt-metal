#!/bin/bash
# finish1187.sh: task #1187's last step, run model-free by the daemon once the detached scoring chain
# stage2b-1187 has ended (rc 0 or not): TABLE.txt is rebuilt, CONCLUSION.txt and the chat message get the
# VBench and background rows that exist, and the final hand-off is written to $TTP_RESULT.
# Renders nothing, starts no scoring and touches no device; safe to run twice.
set -euo pipefail
cd /home/smarton/fasth3/data/t1187
TTP_RESULT="${TTP_RESULT:-}" python3 -I /home/smarton/fasth3/tt-metal/tt-project/t1187/final1187.py
