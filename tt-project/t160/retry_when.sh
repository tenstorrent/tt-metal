#!/bin/bash
# Retired by #818 (user msg #1120): this script opened its own ssh connections to exabox-login (pcopy.sh in parallel).
# Every FastH3 ssh to exabox now goes over the one shared connection: tt-project/harness/bin/fasth3-exabox-conn.
echo "$0: retired (user msg #1120): opens its own ssh to exabox-login; use tt-project/harness/bin/fasth3-exabox-conn" >&2; exit 2
# 255: tunnel down. 1: copy (run 851) still running, or it passed but /data has < 230 GB free.
# 0: copy failed (needs a look), or copy passed and /data has >= 230 GB free (submit e2e).
timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=15 exabox-login true || exit 255
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/851/t160-pcopy3.rc
[ -e $RC ] || exit 1
grep -q PCOPY_OK /home/smarton/fasth3/tt-metal/tt-project/state/runs/851/t160-pcopy3.log || exit 0
avail=$(timeout 30 ssh -o BatchMode=yes exabox-login "df -B1G --output=avail /data | tail -1") || exit 255
[ "${avail// /}" -ge 230 ] && exit 0
exit 1
