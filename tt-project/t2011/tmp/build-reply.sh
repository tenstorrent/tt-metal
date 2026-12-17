#!/bin/bash
# build-reply.sh "<held VBench sentence>": writes tmp/reply.txt and prints its length in characters
cd "$(dirname "$0")"
url=$(git remote get-url origin | sed -E 's#^git@github.com:#https://github.com/#; s#\.git$##')
idx=$(sha256sum /home/smarton/fasth3/private/flash-sparse-schedule/INDEX.txt 2>/dev/null | cut -c1-16)
{ sed -e 's/task 2011/task #2011/; s/task 1808/task #1808/' -e "s#ltx-rt c24324150f4f#ltx-rt $url/commit/c24324150f4f#" reply-head.txt; echo
  python3 - "$1" "${idx:-none}" <<'PY'
import sys
print(open("reply-body.txt").read().replace("@VBHELD@", sys.argv[1]).replace("@IDX@", sys.argv[2]), end="")
PY
} > reply.txt
wc -m < reply.txt
