#!/bin/bash
# Task 1654, blx04 side: remove from lane yyz2-d30u08 what stage1654.sh and the proof jobs added (explicit paths in
# FastH3's own folder; the build belongs to other tasks and stays).
set -u
L=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
ssh -o BatchMode=yes -o ConnectTimeout=15 $L "cd $T && rm -rf tree-c1c2bd5c8ad3 tree-a3bcb6465a02 out/t1654-a-base out/t1654-a-head out/t1654-b-base out/t1654-b-head && rm -f bin/job1654.sh in/drive_flash1654.py tasks/t1654-base.env tasks/t1654-base-off.env tasks/t1654-head.env in/frames/ex4-first-z768x1344.png in/frames/ex4-last-z768x1344.png in/frames/ex4-first-z1344x768.png in/frames/ex4-last-z1344x768.png && for j in jobs/t1654-[ab]-*; do [ -d \"\$j\" ] && rm -rf \"\$j\"; done; ls | grep -c 1654"
