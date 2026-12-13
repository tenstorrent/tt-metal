#!/bin/bash
# task 1736: the first-forward-dense arm's first+last pair videos now (message id 5171 point 3), same names as fd1736.sh makes later.
cd /home/smarton/fasth3/tt-metal || exit 2
for s in 42 43 44; do tt-project/harness/bin/fasth3-cpu bash tt-project/t1736/pairfl1736.sh sol5d1 ex4s-n243-f6-e $s "Sol, first forward dense, tau 1.25" pair-A-stock-vs-D-sol-first-dense-first-last-s$s; done
