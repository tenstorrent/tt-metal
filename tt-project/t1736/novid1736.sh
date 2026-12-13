#!/usr/bin/env bash
# task 1736: the first+last table first. While rows1700/NOVID exists a rows job leaves its videos (part c, about
# 430 MB, 5-14 min under shared lane locks) on the lane, so the table comes back right after the held part. This
# removes NOVID once the first+last table marker is in (or the chain ended), so later rows jobs fetch their videos.
L=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6841/fl1736.log; N=/home/smarton/fasth3/data/flash-sol/rows1700/NOVID
for i in $(seq 1 240); do grep -q 'FL1736_TABLE_FL\|FL1736_END' "$L" && break; sleep 10; done
rm -f "$N"; echo "NOVID1736 removed $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
