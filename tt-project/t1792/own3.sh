#!/bin/bash
# own3.sh (task 1792): our sparse arms against our own dense arm for the cases whose reference is not there yet
# (fl, text4, fl4); each compare takes the box's cpu lock for itself. Output: the run folder's own3.log.
R=/home/smarton/fasth3/tt-metal
for c in fl text4 fl4; do
  $R/tt-project/harness/bin/ttp lock --cpu --timeout 900 yyz2-c21u08 -- bash $R/tt-project/t1792/rows1792.sh own $c 2>&1 | grep -v "^ttp lock: waiting"
done
