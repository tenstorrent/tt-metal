#!/bin/bash
# refold1226.sh: task 1220's refold.sh (read only on task 1205's kept clips, writes the report folder's t1205/ rows) run with
# this project's own interpreter instead of the serving venv's, so nothing can be written under /home/smarton/sulphur.
# usage (project root): tt-project/harness/bin/fasth3-cpu bash tt-project/t1226/refold1226.sh
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
sed 's#^PY=.*#PY="/home/smarton/fasth3/tt-metal/python_env/bin/python3 -B"#' tt-project/t1220/refold.sh > /tmp/refold1226.$$.sh
grep -q '^PY="/home/smarton/fasth3/tt-metal/python_env/bin/python3 -B"$' /tmp/refold1226.$$.sh || { echo "refold1226: PY line not replaced"; rm -f /tmp/refold1226.$$.sh; exit 2; }
PYTHONDONTWRITEBYTECODE=1 bash /tmp/refold1226.$$.sh; rc=$?
rm -f /tmp/refold1226.$$.sh
exit $rc
