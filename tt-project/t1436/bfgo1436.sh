#!/bin/bash
# Task 1436, on a Beanfield box: the first start (render driver, guard, fetch). usage: bfgo1436.sh [r2v]
# Safe to run twice: the driver is restarted by its recorded pid, the guard and the fetch are left when they run.
RESTART=1 SMOKE=0 exec bash /home/smarton/fasth3-ref1436/code/bfstart1436.sh "$@"
