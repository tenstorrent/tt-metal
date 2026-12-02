#!/bin/bash
# t1141: run the read-only pre-delete checks on each candidate of a list.
T=/home/smarton/fasth3/tt-metal/tt-project/t1141
while read -r p; do
  [ -n "$p" ] || continue
  "$T/check1141.sh" "$p"
done < "$1"
echo "checks-end $(TZ=America/Los_Angeles date '+%F %T %Z')"
