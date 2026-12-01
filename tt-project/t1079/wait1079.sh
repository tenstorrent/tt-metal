#!/bin/bash
# t1079 wait probe: exit 0 when the render chain has ended, when it died without its marker, or when the Turbo label
# has ended and the base label is still not through at 00:00 PST 12-01; else 1. Read-only.
D=/home/smarton/fasth3/tt-metal/tt-project/t1079
if [ -e $D/chain1079.done ]; then echo "t1079: chain ended, exit code $(cat $D/chain1079.done)"; exit 0; fi
if ! kill -0 714471 2>/dev/null; then echo "t1079: chain process 714471 is gone without its done marker"; exit 0; fi
if grep -q 'turbo-sw ended' $D/chain1079.results 2>/dev/null && [ "$(date +%s)" -ge 1796112000 ]; then echo "t1079: Turbo clips done, base label still waiting at 00:00 PST"; exit 0; fi
echo "t1079: waiting on the render chain (blx04 broker): $(tail -n 1 $D/chain1079.log 2>/dev/null | cut -c1-120)"; exit 1
