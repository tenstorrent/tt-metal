#!/bin/bash
# post1306.sh: the reads of task 1306's blx04 job(s) that need no CPU reference (bit-equal check, device-only rows).
# CPU only; run through fasth3-cpu (the chain does). Arguments go to post1306.py (--no-note: write the files only).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
exec /home/smarton/fasth3/tt-metal/python_env/bin/python -I "$D/post1306.py" "${T1306_Q:-/home/smarton/fasth3/data/t1306}/post" "$@"
