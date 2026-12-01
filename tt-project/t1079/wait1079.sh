#!/bin/bash
# t1079 wait probe: exit 0 when the render chain has ended (its base label too) or died without its marker; else 1.
# Read-only. (Until 00:00 PST 12-01 it also passed once the Turbo label had ended: that round is measured.)
D=/home/smarton/fasth3/tt-metal/tt-project/t1079
if [ -e $D/chain1079.done ]; then echo "t1079: chain ended, exit code $(cat $D/chain1079.done)"; exit 0; fi
if ! kill -0 714471 2>/dev/null; then echo "t1079: chain process 714471 is gone without its done marker"; exit 0; fi
echo "t1079: waiting on the base H3 clips (render chain, blx04 broker): $(tail -n 1 $D/chain1079.log 2>/dev/null | cut -c1-120)"; exit 1
