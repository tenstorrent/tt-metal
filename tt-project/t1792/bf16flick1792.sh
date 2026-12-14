#!/bin/bash
# bf16flick1792.sh  (task 1792; run detached) waits for the authors' bf16 4-step text clip on yyz2-c21u08
# (ref-text-s42-f4-bf16/DONE, a read-only look once a minute, at most 70 min), then makes its three encodes on the box,
# fetches them and reads the three-clip flicker tables and the Console table (flick1792.sh enc, fetch, read, console).
# Touches no render and no device. Progress lines go to its log.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; TTP=$R/tt-project/harness/bin/ttp
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792; C=ref-text-s42-f4-bf16
now() { TZ=America/Los_Angeles date +"%H:%M:%S PST"; }
end=$(( $(date +%s) + 4200 ))
while :; do
  s=$(timeout 40 ssh -n -o BatchMode=yes -o ConnectTimeout=20 $A "test -e $TB/$C/DONE && echo done; test -e $TB/$C/FAILED && echo failed; ls $TB/$C/frames 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
  case "$s" in
    done*) echo "bf16flick $(now): $C DONE ($s)"; break ;;
    failed*) echo "bf16flick $(now): $C FAILED"; exit 3 ;;
  esac
  [ "$(date +%s)" -ge "$end" ] && { echo "bf16flick $(now): no DONE after 70 min (last look: $s)"; exit 4; }
  sleep 60
done
set -e
$TTP lock --cpu $A -- bash $X/flick1792.sh enc bf16 $C
$TTP lock --cpu $A -- bash $X/flick1792.sh fetch
bash $X/flick1792.sh read
bash $X/flick1792.sh console
echo "bf16flick $(now): tables read"
