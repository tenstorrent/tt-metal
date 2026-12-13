#!/bin/bash
# Chain c4's submit on blx04, through the one-box rule: pair-submit.sh runs the real submit (blx04-submit-real.sh, the
# task's copy of the blx04 template) only while the pair is not on f201, and marks the pair as blx04's when a job is sent.
exec bash /home/smarton/fasth3/data/t1717/job/pair-submit.sh blx04 /home/smarton/fasth3/data/t1717/job/blx04-submit-real.sh "$@"
