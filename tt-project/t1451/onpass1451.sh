#!/bin/bash
# onpass1451.sh: started detached by the run that probe1451.sh woke (not an on_pass_cmd): fetches the folders of the ended runs (logs, records and the clips'
# parts; no file over 300 MB) to /home/smarton/fasth3/data/exabox/<run>, so the next model run reads local files.
# Changes nothing on exabox. Always exit 0; its log is /home/smarton/fasth3/data/t1451/probe/fetch.log.
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/exabox/submit.sh; T=$R/tt-project/t1451/tmp; P=/home/smarton/fasth3/data/t1451/probe
S=$(cat $T/stage.run 2>/dev/null); C=$(cat $T/chk.run 2>/dev/null)
{ date; for r in $C $S; do timeout 400 $X fetch "$r"; echo "fetch $r rc=$?"; done; date; } >> $P/fetch.log 2>&1
exit 0
