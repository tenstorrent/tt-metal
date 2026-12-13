#!/bin/bash
# Task 1740, the 07:45 PST update's step 2: line B1 (bright and dark end of the luma fit against frame 0) of the length
# clips as exported, at frames 8, 24 and a frame at about 80% of each clip (darkL.py = dark96.py with that last frame).
# Reads only; writes /home/smarton/fasth3/data/t1740/swap/read/len-b1.txt. Clips not there yet are named and skipped.
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; O=/home/smarton/fasth3/data/t1740/swap/out/t1740lx-served
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; W=/home/smarton/fasth3/data/t1740/swap/read; mkdir -p $W
row() {  # <clip> <last frame> <label>
  [ -s "$1" ] || { echo "$3: no clip yet"; return; }
  DARK_LAST=$2 $P/harness/bin/fasth3-cpu $R/python_env/bin/python -I $P/t1740/darkL.py $PIC "$1" 2> /dev/null \
    | awk -v l="$3" '/bright end/ { gsub(/[(),]/, ""); f = f " f" $2; b = b " " $(NF - 2); d = d " " $(NF - 7) } END { print l ": frames" f " | bright end" b " | dark end" d }'
}
{
row $O/t1740lx-served-lex4s-n107-f4-a-s44.mp4 86 "4 s 107 frames seed 44"
row $O/t1740lx-served-lex4s-n107-f4-a-s44.mp4 96 "4 s 107 frames seed 44"
row $O/t1740lx-served-lex4s-n107-f4-a-s42.mp4 86 "4 s 107 frames seed 42"
row $O/t1740lx-served-lex4s-n107-f4-a-s42.mp4 96 "4 s 107 frames seed 42"
row $O/t1740lx-served-lex4s-n124-f4-a-s44.mp4 99 "5 s 124 frames seed 44"
row $O/t1740lx-served-lex4s-n124-f4-a-s44.mp4 96 "5 s 124 frames seed 44"
row $O/t1740lx-served-lex4s-n158-f4-a-s44.mp4 126 "6 s 158 frames seed 44"
row $O/t1740lx-served-lex4s-n158-f4-a-s44.mp4 96 "6 s 158 frames seed 44"
row $O/t1740lx-served-lex4s-n192-f4-a-s44.mp4 154 "8 s 192 frames seed 44"
row $O/t1740lx-served-lex4s-n192-f4-a-s44.mp4 96 "8 s 192 frames seed 44"
row /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4 194 "10 s 243 frames seed 44 (task 1712's clip, one encode)"
row /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4 96 "10 s 243 frames seed 44 (task 1712's clip, one encode)"
} | tee $W/len-b1.txt
