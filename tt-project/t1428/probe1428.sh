#!/bin/bash
# Read-only wait probe of FastH3 task #1428. Exit 0 once both chains ended (their .done file is there) or
# died (their process is gone); exit 1 while one still waits on the blx04 broker or runs.
D=/home/smarton/fasth3/tt-metal/tt-project/t1428
for n in hfp4 lxe16; do
  [ -e $D/$n.done ] && continue
  p=$(head -c 12 $D/$n.pid 2>/dev/null | tr -dc 0-9)
  if [ -n "$p" ] && grep -qa chain1428 /proc/$p/cmdline 2>/dev/null; then
    echo "t1428: waits on the blx04 broker jobs of chains hfp4 and lxe16"
    exit 1
  fi
done
echo "t1428: both chains ended"
exit 0
