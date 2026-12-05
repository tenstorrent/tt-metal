#!/bin/bash
# read-only: bytes of files modified since $1 (UTC time), per second-level folder of the data folder
cd /home/smarton/fasth3/data || exit 1
find . -xdev -type f -newermt "$1" -printf '%s\t%n\t%p\n' 2>/dev/null | awk -F'\t' '{split($3,a,"/"); k=a[2]"/"a[3]; if(a[4]!="")k=k"/"a[4]; s[k]+=$1; n[k]++} END{for(k in s) printf "%.2f G\t%d files\t%s\n", s[k]/1e9, n[k], k}' | sort -rn | head -25
