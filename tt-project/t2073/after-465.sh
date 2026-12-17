#!/bin/bash
# Task 2073: once broker job 465 (phase f8) has ended, run the reader on its clips (read-f8.sh). Detached, model-free.
while tt-device-mcp status -j 465 2>/dev/null | grep -qiE 'running|queued'; do sleep 10; done
ls /home/smarton/fasth3/data/t2073/out/f8/ | tr '\n' ' '; echo
exec bash "$(dirname "$0")/read-f8.sh"
