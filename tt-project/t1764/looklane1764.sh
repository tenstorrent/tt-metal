#!/bin/bash
# Lane side, read only: what the task's folder on the lane holds, before its removal (ledger entry 9952).
D=/mnt/raid/smarton/fasth3-c21u08/t1764
[ -d "$D" ] || { echo "NO-FOLDER"; exit 0; }
du -sx -BM "$D"/* 2>/dev/null | sort -n | tail -8
echo "links: $(find "$D" -xdev -type l | wc -l); other-user: $(find "$D" -xdev ! -user "$(id -u)" | wc -l); files: $(find "$D" -xdev -type f | wc -l); hardlinked: $(find "$D" -xdev -type f -links +1 | wc -l)"
find "$D" -xdev -type l | head -3
find "$D" -xdev -name '*lows*-s4[23]*.mp4' ! -name '*cold*' -type f -exec sha256sum {} + | sed "s#$D/##" | sort -k2
