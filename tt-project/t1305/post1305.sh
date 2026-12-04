#!/bin/bash
# post1305.sh: the reads of task 1305's blx04 job (CPU only, 2 threads). Run: tt-project/harness/bin/fasth3-cpu bash post1305.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
exec /home/smarton/fasth3/tt-metal/python_env/bin/python -I "$D/post1305.py" /home/smarton/fasth3/data/t1305/post
