#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
$S/corr2.sh
$S/det.sh
$S/ab.sh 8x4 n8 narrow
echo PHASE1_DONE
