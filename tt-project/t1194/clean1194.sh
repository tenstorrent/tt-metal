#!/bin/bash
# clean1194.sh <command...>: one command of task 1194 that reads files that are not ours (the authors' code, weights,
# frames it made), with the environment emptied (no token of the worker's session in it) and the device mask kept as
# this run has it (devices stay hidden: CPU only). HOME is the task's scratch folder.
D=/home/smarton/fasth3/data/t1185
mkdir -p "$D/home"
exec env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1194 \
  TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}" "$@"
