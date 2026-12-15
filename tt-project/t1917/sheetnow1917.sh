#!/bin/bash
# task 1917, run 7650: R3's decode ended 04:05 PST 12-15 with its 243 frames but no cpu.mp4 (no clip writer on its
# box), so sheetwait1917.sh could never pass. This job runs sheet1917.sh (which now also takes the run log's "done:"
# line for the end of the decode) until it gives the sheet with the half-precision column: a failed copy (code 4,
# the route) is tried again every 60 s until UNTIL (unix seconds). Then it posts the pixel row of the half-precision
# run as a ROWS note and in ltx-rt-mac's thread. No model run is spent on a retry.
# Codes: 0 sheet with the third column, row posted; 5 the sheet tool failed; 6 no pixel row; 75 the wait is over.
# Run detached: ttp detach t1917-sheet3 --step none --idle-ok "copies over the lab route" -- bash tt-project/t1917/sheetnow1917.sh <UNTIL>
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
U=${1:?until}; P=/home/smarton/fasth3/private/t1917
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
while :; do
  o=$(bash tt-project/t1917/sheet1917.sh 2>&1); c=$?
  echo "$o" | tail -n 3 | cut -c1-300
  [ $c = 5 ] && exit 5
  [ $c = 0 ] && case "$o" in *"(with the half-precision column)"*) break ;; esac
  [ "$(date +%s)" -ge "$U" ] && { echo "sheetnow1917: $(now) the wait is over (last code $c)"; exit 75; }
  sleep 60
done
F=$P/pix-r3-half.txt
grep -q '^  frames ' $F 2> /dev/null || { echo "sheetnow1917: $(now) sheet written, but no pixel row in $F"; exit 6; }
fr=$(grep '^  frames ' $F | tail -n 1 | sed 's/^  frames //; s/  /, /g')
sp=$(grep -E '^ +[0-9]+- *[0-9]+: ' $F | sed 's/^ *//; s/ | .*//' | tr '\n' ';' | sed 's/;$//; s/;/; /g')
X="ROWS per-forward read R3 pixels: lxr-fl, 243 frames, the raw decode of the authors' half-precision run (transformer bfloat16) against their fp32 run, luma PSNR in dB. At frames $fr. By span of frames: $sp. The device's clip against the fp32 run at the same frames: 0: 42.47, 8: 24.22, 24: 17.30, 60: 14.15, 120: 14.15, 180: 24.49, 234: 29.61, 242: 43.01. Sheet with the three columns (device, fp32, half precision): $P/sheet-lxr-fl.jpg and sheet-lxr-fl-window.jpg."
X=${X:0:880}
echo "$X" > $P/note-pix-r3.txt
ttp note "$X" > /dev/null 2>&1
ttp note --reply e507442db34a726d "$X [Authored by AI]" > $P/note-pix-r3.id 2>&1
ttp obligation progress o942 "R3 pixel row and the three-column sheet posted $(now): $P/note-pix-r3.txt" > /dev/null 2>&1
echo "sheetnow1917: $(now) pixel row posted (${#X} characters)"
