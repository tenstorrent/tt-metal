# The body the woken run of task 1548 feeds to `bash -s` on the box, once the outage guard lets it reach the box.
# Ends the seven processes listed at 18:19 EST 12-08, each by its literal pid and only when its command line still
# names FastH3's own folder of task 1542 or 1536 and its owner is smarton. Parent shells first, so no next stage
# starts; then the guards; then the two renders.
PIDS="625502 625503 638132 660894 645834 660896 638133"
ours() {  # prints the command line, rc 0 when the pid is still FastH3's
    [ -r "/proc/$1/cmdline" ] || { echo gone; return 1; }
    c=$(tr '\0' ' ' < "/proc/$1/cmdline" | cut -c1-200)
    u=$(stat -c %U "/proc/$1" 2>/dev/null)
    echo "$u: $c"
    case "$u:$c" in
        smarton:*/mnt/raid/smarton/fasth3-t1542/*|smarton:*/mnt/raid/smarton/fasth3-t1536/*) return 0 ;;
    esac
    return 1
}
date '+%H:%M:%S %Z start on '"$(hostname)"
for p in $PIDS; do
    if line=$(ours "$p"); then echo "pid $p TERM ($line)"; kill -TERM "$p"; else echo "pid $p left alone ($line)"; fi
done
sleep 20
for p in $PIDS; do
    if line=$(ours "$p"); then echo "pid $p stayed 20 s, KILL ($line)"; kill -KILL "$p"; fi
done
sleep 2
date '+%H:%M:%S %Z after'
echo "FastH3 processes left (command lines naming /mnt/raid/smarton/fasth3-):"
for d in /proc/[0-9]*; do
    c=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null | cut -c1-220)
    case "$c" in */mnt/raid/smarton/fasth3-*) echo "${d#/proc/} $(stat -c %U "$d" 2>/dev/null): $c" ;; esac
done
echo "END left"
