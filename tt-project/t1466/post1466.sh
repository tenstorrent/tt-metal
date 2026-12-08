#!/bin/bash
# READY1466
# post1466.sh <label>: the CPU step after task #1466's blx04 job (called by chain1466.sh through harness/bin/fasth3-cpu,
# one process, nice 19). It writes the per-forward rows of every label that kept a request (the job's label full and,
# when the time allowed it, srv) to forwards1466.txt and forwards1466.json beside this file. No device, no scoring.
D=$(cd "$(dirname "$0")" && pwd)
exec /home/smarton/fasth3/tt-metal/python_env/bin/python -B -u $D/cmp1466.py full srv
