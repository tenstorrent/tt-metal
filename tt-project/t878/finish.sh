#!/bin/bash
# Task 878: once rmtrees.sh has ended, add its result to NOTES.md and commit the record (the wait's on_pass_cmd).
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t878
{ echo; echo "## Trees removed (finish.sh, $(TZ=America/Los_Angeles date '+%F %H:%M %Z'))"; echo '```'
  grep -E ' (GONE|INUSE|LOCKED|REFUSE) | try=12 ' $T/trees-removed.txt; cat $T/rmtrees.done; echo '```'; } >> $T/NOTES.md
tt-project/harness/bin/tp-commit "tt-project: t878 record of the exabox trees removed" $T/trees-removed.txt $T/rmtrees.done $T/NOTES.md
