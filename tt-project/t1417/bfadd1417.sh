#!/bin/bash
# Task 1417, on a Beanfield box (run 5172): add the static ffmpeg (imageio-ffmpeg wheel, into the render's own venv), start the
# serving-worker guard on the two reserve boxes, and on yyz2-c28u02 try the encode on two copies of the start picture.
B=/home/smarton/fasth3-ref1417
E=(env -i HOME=$B/home TMPDIR=$B/tmp PATH=/usr/bin:/bin)
"${E[@]}" $B/comfy-venv/bin/python -I -m pip install --no-input --no-cache-dir --disable-pip-version-check -q imageio-ffmpeg==0.6.0 2>&1 | tail -n 2 | cut -c1-200
ff=$("${E[@]}" $B/comfy-venv/bin/python -I -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
echo "ffmpeg: $ff: $("$ff" -version | head -n 1 | cut -c1-70); libx264 encoders: $("$ff" -hide_banner -encoders 2> /dev/null | grep -c libx264)"
case $(hostname) in
  *c28u02 | *c28u08)
    if [ -e $B/job/guard.pid ] && grep -qa guard1417 /proc/$(cat $B/job/guard.pid)/cmdline 2> /dev/null; then
      echo "guard already runs"
    else
      (cd $B && setsid nohup bash code/guard1417.sh >> job/guard.out 2>&1 < /dev/null &)
      sleep 4
      echo "guard pid $(cat $B/job/guard.pid); there at its start (not ours, not weka): $(head -c 300 $B/job/guard.base.txt)"
      grep -qa guard1417 /proc/$(cat $B/job/guard.pid)/cmdline && echo "guard alive"
    fi
    ;;
esac
case $(hostname) in
  *c28u02)
    s=$B/tmp/enc-smoke
    mkdir -p $s/frames
    cp $B/ref/ex4-s44-f107-served4-olderos/start-picture.png $s/frames/0000.png && cp $s/frames/0000.png $s/frames/0001.png &&
      bash $B/code/bfenc1417.sh smoke $s/frames $s/smoke.mp4
    rm -rf $B/tmp/enc-smoke
    ;;
esac
p=$(cat $B/job/driver.pid)
grep -qa bf1417 /proc/$p/cmdline && echo "driver $p alive"
tail -n 1 $B/results.txt | cut -c1-200
