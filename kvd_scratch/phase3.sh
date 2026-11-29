#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
$S/ab.sh 8x4 r8 rest
$S/ab.sh carve ca all
$S/ab.sh stage st all
echo PHASE3_DONE
