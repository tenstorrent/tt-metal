#!/bin/bash
# Task 1770 (continues 1740): the length rows of lenread1740.sh once more, in full-range grey levels as line B1's bar
# of 2.0 is written (b1any.py: dark.py's fit ends times 255/219). lenread1740.sh printed darkL.py's own numbers, which
# are in the clip's limited range: that is the whole difference between "+1.8 / +1.8 / +2.1" and "+2.10 / +2.10 / +2.45"
# for task 1712's 10 s clip. Reads only; writes /home/smarton/fasth3/data/t1740/swap/read/len-b1-full.txt.
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; O=/home/smarton/fasth3/data/t1740/swap/out/t1740lx-served
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; W=/home/smarton/fasth3/data/t1740/swap/read; mkdir -p $W/lenraw
row() {  # <clip> <last frame> <label>
  [ -s "$1" ] || { echo "$3: no clip"; return; }
  raw=$W/lenraw/$(basename "$1" .mp4)-f$2.txt
  [ -s $raw ] || DARK_LAST=$2 $P/harness/bin/fasth3-cpu $R/python_env/bin/python -I $P/t1740/darkL.py $PIC "$1" > $raw 2> /dev/null
  echo "$3: $($R/python_env/bin/python -I $P/t1740/b1any.py $raw | grep 'B1 offset' | sed -e 's/^ *[^ ]* *//' -e 's/ | f0 fit.*| / | /')"
}
{
row $O/t1740lx-served-lex4s-n107-f4-a-s44.mp4 86 "4 s 107 frames seed 44"
row $O/t1740lx-served-lex4s-n107-f4-a-s42.mp4 86 "4 s 107 frames seed 42"
row $O/t1740lx-served-lex4s-n124-f4-a-s44.mp4 99 "5 s 124 frames seed 44"
row $O/t1740lx-served-lex4s-n158-f4-a-s44.mp4 126 "6 s 158 frames seed 44"
row $O/t1740lx-served-lex4s-n192-f4-a-s44.mp4 154 "8 s 192 frames seed 44"
row /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4 194 "10 s 243 frames seed 44 (task 1712's clip)"
row /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4 96 "10 s 243 frames seed 44 (task 1712's clip)"
} | tee $W/len-b1-full.txt
