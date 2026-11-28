#!/bin/bash
# CPU-only: submit.sh refuses a time limit over 30 or equal to 20 minutes before any ssh (charter exabox line).
set -u
X=$(dirname "$(readlink -f "$0")"); S=$(mktemp -d); trap 'rm -rf $S' EXIT; fails=0
git init -q $S/w && git -C $S/w -c user.name=t -c user.email=t@t commit -q --allow-empty -m x; echo : > $S/job.sh
for t in 40 20 31; do
  out=$(bash $X/submit.sh $S/w $S/job.sh --time $t 2>&1); rc=$?
  case $out in *"charter Resources, exabox"*) [ $rc = 5 ] && echo "ok   --time $t refused" || { echo "FAIL --time $t rc $rc"; fails=1; };; *) echo "FAIL --time $t: $out"; fails=1;; esac
done
exit $fails
