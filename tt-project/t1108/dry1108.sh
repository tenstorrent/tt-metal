#!/bin/bash
# t1108: the re-pack once on the CPU for both files before a device job depends on it (nothing kept).
P=/home/smarton/fasth3/tt-metal
cd /tmp || exit 1
for f in v1t v1tm025; do
    "$P/tt-project/harness/bin/fasth3-cpu" "$P/python_env/bin/python" -I "$P/tt-project/t1108/repack1108.py" check /home/sulphur/models/v1/$f.safetensors || echo "CHECK_FAILED $f rc $?"
    "$P/tt-project/harness/bin/fasth3-cpu" "$P/python_env/bin/python" -I "$P/tt-project/t1108/repack1108.py" dry /home/sulphur/models/v1/$f.safetensors || echo "DRY_FAILED $f rc $?"
done
echo DRY_ALL_DONE
