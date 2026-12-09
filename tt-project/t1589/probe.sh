#!/bin/bash
# Task 1589 probe (read-only, one ssh over FastH3's shared exabox connection, at most one cluster read per 10 minutes):
# can the shared build of the ltx-rt tip start on exabox, or is a tree with its build key already there?
# exit 0: fh-submit.sh's own check says a bh_wan_machines node of FastH3's is "usable now" for a build (it has its .ok,
#         is idle, not drained, held, kept off or marked bad), or a tree's .built stamp holds the tip's build key.
# exit 1: not yet, the same line each time (detail in tmp/t1589/probe.last).
R=/home/smarton/fasth3/tt-metal
C=$R/tt-project/harness/bin/fasth3-exabox-conn
L=$R/tt-project/exabox/remote/fh-lib.sh
F=/data/smarton/fasth3
S=$R/tmp/t1589; mkdir -p $S
WAIT="t1589: waiting for a bh_wan_machines node of FastH3's that is usable now for a build (exabox, read over the shared connection)"
notyet() { echo "$(TZ=America/Toronto date '+%F %T %Z') $1" > $S/probe.last; echo "$WAIT"; exit 1; }
T=$S/probe.stamp             # a younger answer than 10 minutes is repeated without a read of the cluster
if [ -s $T ] && [ $(( $(date +%s) - $(stat -c %Y $T) )) -lt 600 ]; then
  l=$(cat $T); [ "$l" = notyet ] || { echo "$l"; exit 0; }; echo "$WAIT"; exit 1
fi
$C up > /dev/null 2>&1 || notyet "shared connection not up"
echo notyet > $T
ours=$(sed -n 's/^FH_OURS="\(.*\)"$/\1/p' $L)
# the tip's exabox build key (fh_build_key of remote/fh-lib.sh), from the ltx-rt this checkout fetched last and a
# throw-away index: no fetch and no change to the checkout here; the wake fetches and computes it again
tip=$(git -C $R rev-parse -q --verify origin/ltx-rt 2> /dev/null); key=
if [ -n "$tip" ]; then
  I=$(mktemp -u $S/idx.XXXXXX)
  GIT_INDEX_FILE=$I git -C $R read-tree "$tip" 2> /dev/null && key=$(GIT_INDEX_FILE=$I git -C $R ls-files -s | grep -vE '\.(py|md|ipynb|rst|png|jpg)$' | grep -vE $'\t(tt-project|models|docs|\\.github)/' | sha1sum | cut -d' ' -f1)
  rm -f $I
fi
rs="bash $F/bin/fh-submit.sh --check --mode build --node ${ours// /,} 2>&1 | grep '^bh-glx-'
echo ==stamps
for f in $F/trees/.*.built; do [ -e \"\$f\" ] && echo \"\$(basename \$f) \$(sed -n 's/^build_key=//p' \$f)\"; done
echo ==end"
all=$(timeout 50 $C ssh "echo $(base64 -w0 <<< "$rs") | base64 -d | bash" 2> /dev/null) || notyet "the cluster read did not answer"
grep -qx '==stamps' <<< "$all" && grep -qx '==end' <<< "$all" || notyet "the cluster read came back cut short"
nodes=$(sed '/^==stamps/,$d' <<< "$all")
stamps=$(sed -n '/^==stamps/,/^==end/p' <<< "$all" | grep -v '^==')
if [ -n "$key" ]; then
  have=$(awk -v k="$key" '$2 == k {print $1}' <<< "$stamps" | paste -sd' ')
  if [ -n "$have" ]; then
    echo "$(TZ=America/Toronto date '+%F %T %Z') built already: $have key $key" > $S/probe.last
    echo "t1589: a tree on exabox already has the build key of ltx-rt ${tip:0:12} ($key): $have" | tee $T; exit 0
  fi
fi
now=$(sed -n 's/^\(bh-glx-[^:]*\): usable now$/\1/p' <<< "$nodes" | paste -sd' ')
[ -n "$now" ] || notyet "no node usable now for a build; tip ${tip:0:12} key ${key:0:12} in no stamp ($(wc -l <<< "$stamps") stamps): $(cut -c1-90 <<< "$nodes" | paste -sd';')"
echo "$(TZ=America/Toronto date '+%F %T %Z') usable now: $now" > $S/probe.last
echo "t1589: bh_wan_machines node(s) of FastH3's usable now for a build: $now" | tee $T
