#!/bin/bash
# t997 retry_when of the run-3601 hand-off (read-only): exit 0 once sulphur's copy of the Mystic 0.25 file is whole
# (the final name exists, no .part file beside it), or at 02:00 PST 11-29 whatever its state so a stalled copy
# does not leave the task asleep; 1 before.
F=/home/sulphur/models/v1/v1tm025.safetensors
if [ -s $F ] && ! ls /home/sulphur/models/v1/.v1tm025.safetensors.part.* > /dev/null 2>&1; then
  echo "wait025: $F is whole ($(stat -Lc %s $F) bytes)"; exit 0
fi
part=$(ls /home/sulphur/models/v1/.v1tm025.safetensors.part.* 2> /dev/null | head -1)
echo "wait025: waiting for sulphur's copy of $F ($([ -n "$part" ] && stat -c %s $part || echo no) of about 40222980000 bytes)"
[ "$(date +%s)" -ge 1795946400 ] && { echo "wait025: 02:00 PST reached, waking without the file"; exit 0; }
exit 1
