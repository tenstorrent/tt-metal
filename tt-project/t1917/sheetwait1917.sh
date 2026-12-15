#!/bin/bash
# task 1917: waits for the decode of R3 (the authors' half-precision run of lxr-fl on yyz2-c21u08: 243 PNG frames and
# cpu.mp4 after forward 4, about 02:55 PST 12-15), then builds the sheet with its third column (sheet1917.sh).
# Run detached: ttp detach t1917-sheetw --step none --idle-ok "waits on the CPU run" -- bash tt-project/t1917/sheetwait1917.sh
# Codes: sheet1917.sh's (0 sheet written, 4 a copy failed, 5 the sheet tool failed), 75 the wait is over.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
SH=yyz2-c21u08; SD=/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16
END=$(( $(date +%s) + ${WAIT_S:-43200} ))
while :; do
  m=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=25 $SH "[ -s $SD/cpu.mp4 ] && ls $SD/frames 2>/dev/null | grep -c '^[0-9][0-9][0-9][0-9].png$'")
  [ "${m:-0}" = 243 ] && break
  [ "$(date +%s)" -ge "$END" ] && { echo "sheetwait1917: $(TZ=America/Los_Angeles date +%H:%M) PST the wait is over: R3 has no finished decode"; exit 75; }
  sleep 300
done
sleep 120  # cpu.mp4 is the last file of the decode: let it close
echo "sheetwait1917: $(TZ=America/Los_Angeles date +%H:%M) PST R3's decode is there"
bash tt-project/t1917/sheet1917.sh
