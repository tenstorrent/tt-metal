#!/bin/bash
# chain-d30.sh: task 1776's jobs on yyz2-d30u08, one after the other: ErosMax main, ErosMax voice, LightX2V voice.
# A part that stops does not stop the next one (they are independent); the exit is the worst of the three.
HERE=$(cd "$(dirname "$0")" && pwd); worst=0
bash $HERE/chain1776.sh erosmax; rc=$?; [ $rc -le $worst ] || worst=$rc
bash $HERE/chain1776.sh erosmax voice; rc=$?; [ $rc -le $worst ] || worst=$rc
BOX=yyz2-d30u08 bash $HERE/chain1776.sh lightx2v voice; rc=$?; [ $rc -le $worst ] || worst=$rc
exit $worst
