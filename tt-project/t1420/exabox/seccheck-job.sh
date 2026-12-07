#!/bin/bash
# task 1420: the seconds-long CPU-only pre-check of an exabox node, before anything else of this task runs there (charter
# Resources): the node answers, its CPUs, memory and hugepages are recorded, the task's folder is readable from it. Opens no
# device, uses no hugepages, loads no model, writes nothing outside its job folder.
T=/data/smarton/fasth3/t1420
echo "host $(hostname) $(date -u +%FT%TZ) kernel $(uname -r)"
echo "nproc $(nproc) cores $(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg)"
lscpu | grep -E 'Model name|^Socket'
free -g | sed -n 1,2p
grep -E 'MemAvailable|HugePages_(Total|Free)|Hugepagesize' /proc/meminfo
[ -x $T/venv/bin/python ] && [ -r $T/bin/ref1420.py ] && [ -d $T/model ] || { echo "SECCHECK FAIL: $T is not readable from this node"; exit 8; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); hp=$(awk '/HugePages_Free/ {print $2}' /proc/meminfo)
[ "${hp:-0}" -gt 0 ] || { echo "SECCHECK FAIL: no free hugepages (the charter leaves such a node out until a later pre-check passes)"; exit 8; }
[ "$avail" -ge 170 ] || { echo "SECCHECK FAIL: $avail GB available, the render needs 170"; exit 8; }
echo "SECCHECK PASS: $avail GB available, $hp free hugepages"
