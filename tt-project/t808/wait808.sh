#!/bin/bash
# retry_when of t808's last wait (read-only). Exit 0 once the partial VBench driver ended and pipe808 has its
# quality rows and 72-frame timing (or ended), or at 11:15 PST 11-27 whatever the state; 1 until then.
D=/home/smarton/fasth3/tt-metal/tt-project/t808; RUNS=/home/smarton/fasth3/tt-metal/tt-project/state/runs
[ "$(date +%s)" -ge "$(date -d '2026-11-27 19:15 UTC' +%s)" ] && { echo "t808: 11:15 PST reached; report what exists"; exit 0; }
ttp detach --check $RUNS/3109/vb3-808.rc > /dev/null 2>&1; v=$?
ttp detach --check $RUNS/3090/pipe808.rc > /dev/null 2>&1; p=$?
if [ $v != 1 ] && { [ $p != 1 ] || grep -qs '72-frame timing' $D/pipe808.steps; }; then echo "t808: rows ready (vb3 rc $v, pipe rc $p)"; exit 0; fi
echo "t808 waits: vb3 rc $v, pipe rc $p: $(tail -n 1 $D/pipe808.steps | cut -c1-90); $(tail -n 1 $D/b.log | cut -c1-90)"; exit 1
