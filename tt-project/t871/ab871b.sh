#!/bin/bash
# t871 second round on blx04: the reworked test_row_max_growth on c2 and c1 (same md5 expected per id) and the 15
# nightly ids on c2, in a fresh results folder. Same units and markers as ab871.sh.
T871_AB=/home/smarton/fasth3/data/t871/ab2 T871_UNITS="growth.c2 growth.c1 ids" exec bash /home/smarton/fasth3/tt-metal/tt-project/t871/ab871.sh
