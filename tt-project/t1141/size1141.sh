#!/bin/bash
# t1141: the disk check's own figure, then one size listing of the data folder's first level.
# Read-only. Niced, on FastH3's cores (16-31), 15-minute limit on the listing.
D=/home/smarton/fasth3/data
echo "start $(TZ=America/Los_Angeles date '+%F %T %Z')"
echo "df: $(df -BG --output=avail,used /home | tail -1)"
# the same measure the check takes (fasth3-blx04-disk: timeout 120 du -sxBG)
echo "check-figure: $(nice -n 19 taskset -c 16-31 timeout 120 du -sxBG "$D" 2>/dev/null | cut -f1) (empty = scan timed out, unknown)"
nice -n 19 taskset -c 16-31 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-blx04-disk
echo "check-rc: $?"
echo "listing:"
nice -n 19 taskset -c 16-31 timeout 900 du -s --block-size=G "$D"/* 2>/dev/null | sort -rn
echo "listing-rc: ${PIPESTATUS[0]}"
echo "end $(TZ=America/Los_Angeles date '+%F %T %Z')"
