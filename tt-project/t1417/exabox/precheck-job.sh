#!/bin/bash
# task 1417 pre-check of an exabox node for CPU renders of the authors' code: no device use, seconds long.
echo "node=$(hostname -s) nproc=$(nproc) $(lscpu | grep -m1 'Model name' | sed 's/  */ /g')"
lscpu | grep -E '^(Socket|Core|Thread|NUMA node\(s\))' | sed 's/  */ /g' | tr '\n' ';'; echo
free -g | sed -n 1,2p
for p in python3 python3.10 python3.11 python3.12; do command -v $p >/dev/null && echo "$p: $($p --version 2>&1) venv=$($p -c 'import venv, ensurepip; print("ok")' 2>&1 | tail -1)"; done
echo "hf: $(timeout 15 curl -sI -o /dev/null -w '%{http_code}' https://huggingface.co/TenStrip/10Eros-Max/resolve/main/README.md 2>&1)"
echo "pypi: $(timeout 15 curl -sI -o /dev/null -w '%{http_code}' https://download.pytorch.org/whl/cpu/ 2>&1)"
df -h /data /tmp 2>&1 | sed 's/  */ /g'
ls -d /data/smarton/fasth3 >/dev/null && echo "data-visible=yes"
echo PRECHECK_DONE
