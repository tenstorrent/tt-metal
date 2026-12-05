#!/bin/bash
# read-only: bytes of files by modification-time window (UTC), per second-level folder
cd /home/smarton/fasth3/data || exit 1
find t1327 t1342 t1320 t1332 t1329 t1334 t1328 t1324 t1306 t1321 t1330 t1340 t1345 -xdev -type f -newermt '2026-12-05 13:38:00' -printf '%T@\t%s\t%n\t%p\n' 2>/dev/null
