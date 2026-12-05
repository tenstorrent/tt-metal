#!/bin/bash
# match1313.sh: the read of task 1313 (CPU only). Usage: fasth3-cpu tt-project/t1313/match1313.sh run|sheets|table
export TZ=America/Los_Angeles
exec /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1313/match1313.py "$@"
