#!/bin/bash
# retry_when of task 1542 (run 5867, after the coordinator update of 18:26 EST 12-08): passes when yyz2-d30u08 or
# yyz2-c31u02 reads free now. One read-only look; it starts nothing and never reaches the ten withdrawn boxes.
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1542/bean/go1542.sh --probe
