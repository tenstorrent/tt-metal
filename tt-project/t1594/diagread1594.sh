#!/bin/bash
# FastH3 task 1594: the mechanical part of the wake after run 6082. The diagnostic job (detached as diag1594) has
# ended: write its rc and, when it ended 0, diag1594.py's lines (plain ssh, no device) to DIAG.txt and print them.
# Not an on_pass_cmd: a worker reads and judges the lines, then runs handoff1594.py done <reading file>.
D=/home/smarton/fasth3/data/t1594
R=/home/smarton/fasth3/tt-metal
RUN=$R/tt-project/state/runs/6082
cd $R || exit 1
{
  echo "diag1594 rc: $(cat $RUN/diag1594.rc 2> /dev/null || echo none)"
  echo "log tail:"
  tail -5 $RUN/diag1594.log 2> /dev/null | cut -c1-300
  if [ "$(cat $RUN/diag1594.rc 2> /dev/null)" = 0 ]; then
    timeout 120 python_env/bin/python tt-project/t1594/diag1594.py flashon-d26x 2>&1 | cut -c1-600
  fi
} > $D/DIAG.txt.new 2>&1
mv $D/DIAG.txt.new $D/DIAG.txt
head -40 $D/DIAG.txt
exit 0
