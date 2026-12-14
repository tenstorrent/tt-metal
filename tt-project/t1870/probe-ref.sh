#!/bin/bash
# t1870: retry_when probe for the constructed CPU reference on yyz2-d26u08 (read-only, project root).
# Exit 0 when there is something to read: forward 1's file is there and has not been read yet (the wake that reads
# it touches $D/F1-READ), or both forwards are DONE, or the render's pid is gone, or it is 12:30 PST 12-14 with no
# forward 1 yet (late: read the rate and say the new end). Exit 1 while not yet (the same line each time); ssh
# failing gives 255 and keeps the wait asleep.
T=/home/smarton/fasth3-t1870/ref-flv-s42
D=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref
s=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 "if test -e $T/FORWARDS-DONE; then echo done; elif ! test -d /proc/3966564; then echo gone; elif test -e $T/forward00.pt; then echo f1; else echo run; fi")
rc=$?
[ $rc -eq 255 ] && exit 255
case $s in
done) echo "task 1870: the constructed reference has both forwards"; exit 0 ;;
gone) echo "task 1870: the reference render's pid is gone with no FORWARDS-DONE"; exit 0 ;;
f1) [ -e $D/F1-READ ] || { echo "task 1870: forward 1 of the constructed reference is there"; exit 0; } ;;
run) if [ "$(date +%s)" -ge 1797280200 ]; then echo "task 1870: 12:30 PST and no forward 1 yet: read the rate"; exit 0; fi ;;
*) exit 1 ;;
esac
echo "task 1870 waits on the constructed reference on yyz2-d26u08"; exit 1
