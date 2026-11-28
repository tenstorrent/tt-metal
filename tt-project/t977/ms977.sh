#!/bin/bash
# t977: finish task 946's motion_smoothness rows (its chain946 died in the host reboot of 07:54 PST 11-28), then
# its VBench table. Serial, through fasth3-score's shared places on blx04. Read-out: $O/vbsum.txt, also appended to
# task 946's final.txt; markers $O/ms.done ("<vbsum rc> <clips> <not there> <fast lines left> <lines left>") and,
# when no score line is left, task 946's own post.done.
set -u
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t946; H=$G/tt-project/harness/bin
R=/home/smarton/fasth3/data/t946; O=/home/smarton/fasth3/data/t977/post
PY="$G/python_env/bin/python -I"
mkdir -p $O; rm -f $O/ms.done
$PY $D/vblist946.py --part ms > $O/list.ms.txt
s=0
if [ -s $O/list.ms.txt ]; then $H/fasth3-score --local --list $O/list.ms.txt; s=$?; fi
$PY $D/vbsum946.py > $O/vbsum.txt 2>&1; v=$?
stage="$($PY $D/vblist946.py --stage)"
read -r clips miss fast left <<< "$stage"
{
  echo; echo "== motion_smoothness rows added by task 977 at $(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')" \
    "(score rc=$s, vbsum rc=$v, score lines left: $left)"
  cat $O/vbsum.txt
} >> $R/post/final.txt
[ "$left" = 0 ] && echo "$v $left" > $R/post.done
echo "$v $stage" > $O/ms.done
