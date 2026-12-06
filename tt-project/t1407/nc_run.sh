#!/bin/bash
# near-copy measure over a list of clips (task 1407); CPU only, one process, through fasth3-cpu
set -u
cd /home/smarton/fasth3/tt-metal
L=${1:?list}; O=${2:?out.jsonl}
mapfile -t CLIPS < "$L"
exec tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1407/nearcopy1407.py "$O" "${CLIPS[@]}"
