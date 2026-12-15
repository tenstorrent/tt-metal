#!/bin/bash
# Task 1936: one box per arm (never the same arm on two boxes). claim1936.sh <box> <arm,arm,...> prints the arms
# this box may render: base, build and warm always; another arm only when no other box holds it (it is then
# written down as this box's). Claims: /home/smarton/fasth3/data/t1936/claims.txt, lines "<arm> <box> <when>".
# An arm moves to another box only by an edit of that file, and only while its box has rendered no clip of it.
# Exit 75 with no output when the file's lock is not had in 20 s: the caller sends nothing then.
Q=/home/smarton/fasth3/data/t1936; C=$Q/claims.txt; BOX=${1:?box}; ARMS=${2:?arms}
exec 9>> $C.lock; flock -w 20 9 || exit 75
out=
for a in ${ARMS//,/ }; do
  case $a in base|build|warm) out="$out,$a"; continue ;; esac
  o=$(awk -v a="$a" '$1 == a { print $2; exit }' $C 2> /dev/null)
  if [ -z "$o" ]; then echo "$a $BOX $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $C; o=$BOX; fi
  [ "$o" = "$BOX" ] && out="$out,$a"
done
echo "${out#,}"
