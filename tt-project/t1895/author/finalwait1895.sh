#!/bin/bash
# finalwait1895.sh: project host, light: the unchanged `final1895c.sh wait` (all six controls calibrated -> the freeze
# and the six case records on the rows rig -> rows/final/FINAL.txt) with shim1895/ssh first on PATH, so that its 60 s
# polls never read a rig that gave no answer in the last 10 min (box note of 11:55 PST 12-16). Nothing else differs.
X=/home/smarton/fasth3/tt-metal/tt-project/t1895/author
export PATH=$X/shim1895:$PATH
exec bash $X/final1895c.sh wait
