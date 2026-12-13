#!/bin/bash
# Task 1717 part B's wait (the LightX2V padding arms on f201). Read only, one line, under a minute.
# exit 0: the chain ended (CHAIN-END with DONE, FAILED or HELD), or no chain runs and f201 answers and its gate says GO
# (the wake starts chain1717b.sh), or it is 23:00 PST 12-12 (order o671 is due 23:59 PST). exit 1: not yet.
F=/home/smarton/fasth3/data/t1717/padb
if [ -s $F/CHAIN-END ]; then
  case $(cat $F/CHAIN-END) in
  *" ROUTE:"*) ;;  # the route was lost under the chain: wait for it again, below
  *) echo "t1717: the padding chain ended: $(cut -c1-160 $F/CHAIN-END)"; exit 0 ;;
  esac
fi
if [ -s $F/chain.pid ] && kill -0 "$(cat $F/chain.pid)" 2> /dev/null; then echo "t1717: the padding chain runs on f201"; exit 1; fi
if test "$(date +%s)" -ge "$(date -d '2026-12-13 07:00:00 UTC' +%s)"; then echo "t1717: 23:00 PST, order o671 is due at 23:59 PST"; exit 0; fi
if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 f201 true > /dev/null 2>&1; then
  g=$(timeout 30 /home/smarton/fasth3/tt-metal/tt-project/t1597/gate1597.sh check 2> /dev/null | head -n 1 | cut -c1-4)
  if [ "$g" = "GO" ]; then echo "t1717: f201 answers and its gate says GO"; exit 0; fi
fi
echo "t1717: waiting for a route to f201 and its gate"
exit 1
