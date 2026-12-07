#!/bin/bash
# task 1417 pre-check of an exabox node for CPU renders of the authors' code: no device use, seconds long.
# Last line PRECHECK_PASS, or PRECHECK_FAIL with the reason (free hugepages, memory for a render, the network for staging).
echo "node=$(hostname -s) nproc=$(nproc) $(lscpu | grep -m1 'Model name' | sed 's/  */ /g')"
lscpu | grep -E '^(Socket|Core|Thread|NUMA node\(s\))' | sed 's/  */ /g' | tr '\n' ';'; echo
free -g | sed -n 1,2p
hp=$(awk '/HugePages_Free/ {f = $2} /Hugepagesize/ {s = $2} END {print int(f * s / 1024)}' /proc/meminfo)
echo "hugepages: free $hp MiB ($(grep -E 'HugePages_(Total|Free)|Hugepagesize' /proc/meminfo | tr -s ' ' | tr '\n' ' '))"
mem=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); cores=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
echo "mem_available_gb=$mem physical_cores=$cores load=$(cut -d' ' -f1-3 /proc/loadavg)"
hf=$(timeout 15 curl -sI -o /dev/null -w '%{http_code}' https://huggingface.co/TenStrip/10Eros-Max/resolve/main/README.md 2>&1)
echo "hf: $hf"
echo "pypi: $(timeout 15 curl -sI -o /dev/null -w '%{http_code}' https://download.pytorch.org/whl/cpu/ 2>&1)"
df -h /data /tmp 2>&1 | sed 's/  */ /g'
ls -d /data/smarton/fasth3 >/dev/null && echo "data-visible=yes"
echo "squeue: $(command -v squeue || echo none) SLURM_CONF=${SLURM_CONF:-unset}; others waiting: $(bash /data/smarton/fasth3/t1417/bin/others1417.sh $(hostname -s) pending 2>&1 | head -2 | tr '\n' '|')"
why=
[ "$hp" -ge 1024 ] || why="$why free hugepages $hp MiB under 1024;"
[ "$mem" -ge 120 ] || why="$why $mem GB of memory available, a render needs 120;"
case "$hf" in 2* | 3*) ;; *) why="$why Hugging Face not reachable ($hf);" ;; esac
echo PRECHECK_DONE
[ -z "$why" ] && echo PRECHECK_PASS || echo "PRECHECK_FAIL:$why"
