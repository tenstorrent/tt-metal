#!/bin/bash
# vbdone1508.sh: task 1508, on_pass_cmd of the wait on the scoring list: append the VBENCH section to round2/PROPOSAL.txt (once).
# Model-free; starts nothing on a device or a scoring host; its output goes to round2/vb/vbdone1508.log.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
python3 tt-project/t1508/handoff1508.py proposal >> /home/smarton/fasth3/private/eros-adapters/round2/vb/vbdone1508.log 2>&1
