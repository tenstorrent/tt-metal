#!/bin/bash
# t1672, box side of cachefix1672.sh (sent over ssh as `bash -s -- <lane folder> <step>`): his tree's weight cache
# t1672/dit as a tree of its own whose files are links into the lane's own cache (never written to) or copies from
# the project host. CPU only, nice 19, no device, no lock; writes only under <lane folder>/t1672.
#   build   t1672/dit.new from t1672/in/dit-manifest.txt (size path); paths with no same-size file in the lane's
#           cache go to t1672/in/dit-missing.txt
#   sha     sha256 of the paths of t1672/in/dit-check.txt that exist in dit.new, to stdout (sha  path)
#   drop    removes the paths of t1672/in/dit-bad.txt from dit.new (a link or a part copy; the lane's cache stays)
#   swap    dit.new becomes dit once every manifest path is there with its size; writes t1672/CACHE-OK
set -u
F=${1:-}; STEP=${2:-}
case $F in /mnt/raid/smarton/fasth3-[a-z0-9]*) ;; *) echo "cachelane1672: $F is no lane folder"; exit 2 ;; esac
X=$F/t1672; SRC=$F/cache/dit/minimax-h3; N=$X/dit.new/minimax-h3; M=$X/in/dit-manifest.txt
[ -s $M ] || { echo "cachelane1672: no manifest at $M"; exit 3; }
found() { (cd $1 && find -L . -type f -printf '%s %P\n' | LC_ALL=C sort); }
case $STEP in
  build)
    rm -rf $X/dit.new; mkdir -p $N || exit 3
    : > $X/in/dit-missing.txt
    while read -r s p; do
      leaf=${p%%/*}; rest=${p#*/}; lay=${rest%%/*}; f=${rest#*/}
      mkdir -p "$(dirname "$N/$p")"
      if [ "${p##*/}" = cache_dict.json ]; then : > "$N/$p"; continue; fi   # his tree only asks whether it is a file
      src=
      for c in $SRC/$leaf/$lay $SRC/$leaf/${lay}_*; do   # our tip names some layout folders <layout>_<hash>
        [ -f "$c/$f" ] && [ "$(stat -L -c %s "$c/$f")" = "$s" ] && { src=$c/$f; break; }
      done
      if [ -n "$src" ]; then ln -s "$src" "$N/$p"; else echo "$p" >> $X/in/dit-missing.txt; fi
    done < $M
    echo "built: $(find $N -type l | wc -l) links, $(wc -l < $X/in/dit-missing.txt) missing"
    ;;
  sha)
    cd $N || exit 3
    rm -rf $X/in/sha.d; mkdir -p $X/in/sha.d || exit 3   # a file per batch: four writers on one pipe could mix lines
    while read -r p; do [ -f "$p" ] && printf '%s\0' "$p"; done < $X/in/dit-check.txt \
      | nice -n 19 xargs -0 -r -n 24 -P 4 sh -c 'sha256sum "$@" > '$X/in/sha.d/'$$.out' _ || exit 6
    cat $X/in/sha.d/*.out 2> /dev/null | LC_ALL=C sort -k2
    rm -rf $X/in/sha.d
    ;;
  drop)
    cd $N || exit 3
    while read -r p; do case $p in /*|*..*) ;; *) rm -f -- "$p" ;; esac; done < $X/in/dit-bad.txt
    ;;
  swap)
    LC_ALL=C sort $M > $X/in/dit-manifest.sorted
    left=$(LC_ALL=C comm -23 $X/in/dit-manifest.sorted <(found $N) | wc -l)
    [ "$left" = 0 ] || { echo "cachelane1672: $left manifest paths are not in dit.new with their size: no swap"; exit 6; }
    if [ -e $X/dit ]; then rm -rf $X/dit.old; mv $X/dit $X/dit.old || exit 6; fi
    mv $X/dit.new $X/dit || exit 6
    rm -rf $X/dit.old
    echo "manifest $(sha256sum < $M | cut -c1-64) $(wc -l < $M) files, $(find $X/dit -type l | wc -l) links," \
      "$(find $X/dit -type f | wc -l) own files, $(TZ=America/Toronto date '+%m-%d %H:%M:%S EST')" > $X/CACHE-OK
    cat $X/CACHE-OK
    ;;
  *) echo "cachelane1672: step build, sha, drop or swap"; exit 2 ;;
esac
