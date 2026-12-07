#!/bin/bash
# t1428: export and measure the rendered 'before' clips (blx04 jobs 503 and 504) with task #1419's own tool and arm,
# so both clips of a pair carry one encode (raw x264 veryfast crf 17, mbtree off, no filter). CPU only, one process at a time.
set -u
R=/home/smarton/fasth3/tt-metal
PY=$R/python_env/bin/python
CPU=$R/tt-project/harness/bin/fasth3-cpu
M5=$R/tt-project/t1345/measure1345.py
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
D=/home/smarton/fasth3/data/t1428
O=$D/post
BOX=100,330,320,240
mkdir -p $O/clips $O/rows $O/bgkept $O/log
for s in 44 42 43; do
  for lab in hfp lxe16; do
    if [ $lab = hfp ]; then n=hfp-ex4s-n107-f8-a-s$s; else n=lxe16-ex4s-n243-f4-a-s$s; fi
    c=$O/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
      "$CPU" "$PY" -I "$M5" export $D/out/$lab/$n.yuv $D/frames/ex4-first.png $O/clips --arms raw > $O/log/$n.export.json 2>> $O/log/export.err </dev/null || echo "FAILED export $n"
    fi
    o=$O/rows/$n-raw.txt
    if [ ! -s "$o" ]; then
      if [ $lab = hfp ]; then
        env BOX=$BOX MARGIN=16 FRAMES=0,8,24,96 "$CPU" "$PY" -I "$M5" rows "$PIC" "$c" > "$o.tmp" 2>> $O/log/rows.err </dev/null && mv "$o.tmp" "$o" || echo "FAILED rows $n"
      else
        env BOX=$BOX MARGIN=16 "$CPU" "$PY" -I $CHAT/perframe.py "$PIC" "$c" > "$o.tmp" 2>> $O/log/rows.err </dev/null && mv "$o.tmp" "$o" || echo "FAILED rows $n"
      fi
    fi
    b=$O/bgkept/$n-raw.json
    if [ ! -s "$b" ]; then
      r=$("$CPU" "$PY" -I $CHAT/bgkept.py "$c" </dev/null 2>> $O/log/bgkept.err | tail -1)
      case "$r" in \{*) echo "$r" > "$b" ;; *) echo "FAILED bgkept $n" ;; esac
    fi
    echo "done $n"
  done
done
cd $R && "$CPU" python3 tt-project/t1428/mkmedia.py hyperflow-s44 hyperflow-s42 hyperflow-s43 darkening-r-s44 darkening-r-s42 darkening-r-s43
echo "post1428 end rc $?"
