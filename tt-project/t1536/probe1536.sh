#!/bin/bash
# probe1536.sh [RC FILE OF THE CHAIN]: the retry_when of task 1536. Read-only and model-free; it opens no clip.
# Exit 0 once the chain go1536.sh has ended in any way (the render is fetched, it failed, or a deadline passed); else 1
# with the same line each time (progress is in /home/smarton/fasth3/data/t1536/go1536.log).
M=/home/smarton/fasth3/data/t1536/started
for f in fetched FAILED DEADLINE; do
  [ -e "$M/$f" ] && { echo "task 1536: the chain ended ($f)"; exit 0; }
done
RC=${1:-}
# no marker: the harness's own check of the chain's job (prints "go1536: running" and exits 1 while it runs; 0 once it ended)
[ -n "$RC" ] && exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC"
echo "task 1536: waiting on the bf16 render (the route to its Beanfield host, then 6 forwards)"
exit 1
