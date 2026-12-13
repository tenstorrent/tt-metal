#!/bin/bash
# lines1745.sh <clip name>...: RULE.txt's lines A and B on TT Console's picture clips, with the measures of task 1712's
# rows, unchanged and read only: /home/smarton/chat-run/first.py and dark.py against the start picture, and for
# first+last clips the last frame against the last picture (t1712/lastA1712.py for the PSNR, t1712/tmp/b3.py for the
# mean luma offset). Each on the re-encoded clip (enc, what the columns read) and on the delivered file (del).
# V=enc or V=del picks one of the two (default both). The clips are downloads: Python runs with -I, from this folder. One process at a time through fasth3-cpu.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; LAST=/home/smarton/fasth3/data/t1431/frames/ex4-last.png
E=$D/enc; M=$D/measures; mkdir -p $M; cd $P/t1745
for v in ${V:-enc del}; do
  for c in "$@"; do
    f=$E/$c.mp4; [ $v = del ] && f=$D/clips/$c/$c.mp4
    [ -s $f ] || { echo "lines1745: no $v file for $c"; continue; }
    grep -qx "== $c" $M/console-$v.rule.txt 2>/dev/null && continue
    {
      echo "== $c"
      echo "-- first.py"; $CPU $PY -I /home/smarton/chat-run/first.py $PIC $f
      echo "-- dark.py"; $CPU $PY -I /home/smarton/chat-run/dark.py $PIC $f
      case $c in *-e-s[0-9]*) echo "-- last frame against the last picture"; $CPU $PY -I $P/t1712/lastA1712.py $LAST $f ;; esac
    } >> $M/console-$v.rule.txt 2>> $M/console.err
    case $c in *-e-s[0-9]*) $CPU $PY -I $P/t1712/tmp/b3.py $LAST $f >> $M/console-$v.b3.txt 2>> $M/console.err ;; esac
    echo "lines1745: $v $c $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
    /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report result --key "$v-$c" "lines A and B read on $c ($v)" > /dev/null 2>&1
  done
done
