#!/bin/bash
# Task 1436, on the Beanfield box a render moves to: put the kept state copied from blx04 (tmp-move/<KEY>/, with the old
# box's sha256 list tmp-move/<KEY>.sha256) in ref/<KEY> once every listed file equals the list, and the old box's
# results.txt, rows.txt and driver.log (tmp-move/box/) before this box's own, so the rows stay one series.
# It never works under a running driver. Safe to run twice. usage: bfplace1436.sh KEY "<one line for driver.log>"
B=/home/smarton/fasth3-ref1436; key=${1:-}; M=$B/tmp-move; shift; line="$*"  # the words arrive split by ssh
[ -n "$key" ] || { echo "usage: bfplace1436.sh KEY [line]"; exit 2; }
d=$(cat $B/job/driver.pid 2> /dev/null)
if [ -n "$d" ] && grep -qa bf1436 /proc/$d/cmdline 2> /dev/null; then echo "a driver runs here (pid $d): nothing placed under it"; exit 3; fi
if [ -d "$M/$key" ]; then
  [ -s "$M/$key.sha256" ] || { echo "no sha256 list $M/$key.sha256"; exit 4; }
  [ -e "$B/ref/$key" ] && { echo "ref/$key is there already: $(ls $B/ref/$key | head -n 5 | tr '\n' ' ')"; exit 5; }
  (cd "$M/$key" && sha256sum -c --quiet "$M/$key.sha256") || { echo "a copied file is missing or differs from the old box's"; exit 6; }
  mkdir -p $B/ref && mv "$M/$key" "$B/ref/$key" || exit 7
  echo "placed: $(grep -c . "$M/$key.sha256") files equal the old box's sha256 list"
fi
[ -e "$B/ref/$key/p2-fwd-0.json" ] || { echo "no kept forward in ref/$key"; exit 8; }
if [ -d "$M/box" ] && [ ! -e "$M/box.placed" ]; then
  for f in results.txt rows.txt driver.log; do
    [ -s "$M/box/$f" ] || continue
    { cat "$M/box/$f"; if [ -e "$B/$f" ]; then cat "$B/$f"; fi; } > "$B/$f.new" && mv "$B/$f.new" "$B/$f"
  done
  [ -n "$line" ] && echo "$(date -u +%FT%TZ) $line" >> $B/driver.log
  touch "$M/box.placed"
fi
echo "$(hostname -s) $(date -u +%FT%TZ): ref/$key holds $(ls $B/ref/$key | wc -l) files, forwards kept $(ls $B/ref/$key | grep -c -- '-fwd-[0-9]*\.json$'); results.txt $(grep -c . $B/results.txt 2> /dev/null) rows, rows.txt $(grep -c . $B/rows.txt 2> /dev/null) rows"
ls $B/small.done $B/push.done 2>&1 | tr '\n' ' '; echo
