#!/bin/bash
# audio1540.sh: the audio's own quality rows (loudness, peak, clipping, noise floor) of the 112-core arm (ON) and the off arm,
# Flash 15 s first + last, seeds 44/42/43. Audio streams only (-vn); one ffmpeg at a time. Writes AUDIO-1540.txt.
O=/home/smarton/fasth3/data/t1540/out; T=/home/smarton/fasth3/data/t1540/AUDIO-1540.txt
{ echo "arm seed | integrated LUFS | loudness range LU | mean dB | peak dB | astats: peak count, noise floor dB, RMS dB"
for a in flashon112_15 flashx0_15; do for s in 44 42 43; do f=$O/$a/$a-ex4s-n362-f6-e-s$s.mp4
  [ -f "$f" ] || { echo "$a $s | missing $f"; continue; }
  L=$(ffmpeg -hide_banner -nostdin -threads 1 -i "$f" -vn -af ebur128,volumedetect,astats=measure_perchannel=none -f null - 2>&1)
  i=$(echo "$L" | grep -E '^\s+I:' | tail -1 | awk '{print $2}'); r=$(echo "$L" | grep -E '^\s+LRA:' | tail -1 | awk '{print $2}')
  m=$(echo "$L" | grep -o 'mean_volume: [-0-9.]*' | awk '{print $2}'); p=$(echo "$L" | grep -o 'max_volume: [-0-9.]*' | awk '{print $2}')
  pc=$(echo "$L" | grep -o 'Peak count: [0-9.]*' | tail -1 | awk '{print $3}'); nf=$(echo "$L" | grep -o 'Noise floor dB: [-0-9.a-z]*' | tail -1 | awk '{print $4}')
  rms=$(echo "$L" | grep -o 'RMS level dB: [-0-9.a-z]*' | tail -1 | awk '{print $4}')
  echo "$a $s | $i | $r | $m | $p | $pc, $nf, $rms"
done; done; } > $T.tmp; mv $T.tmp $T; cat $T
