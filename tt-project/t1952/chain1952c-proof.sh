#!/bin/bash
# Task 1952: proof, with no device and no broker, that chain1952c.sh names its step-done marker by chain and step.
#   bash chain1952c-proof.sh [<chain script>]   (default: the one beside this file; the script of 8cb8bdedf4a5 fails case 2)
# The copy under test gets a temp folder as D, a stub as the sender and a stub ttp on PATH. A copy that still
# names a real folder, box or sender is refused before it runs.
set -u
src=${1:-$(dirname "$0")/chain1952c.sh}
T=$(mktemp -d) || exit 2; trap 'rm -rf "$T"' EXIT
mkdir -p $T/bin $T/d; : > $T/calls
printf '#!/bin/bash\necho "$4" >> %s/calls\necho "RESULT stub ok"\n' $T > $T/send.sh
printf '#!/bin/bash\nexit 0\n' > $T/bin/ttp; chmod +x $T/send.sh $T/bin/ttp
sed -e "s|^cd /home/smarton/fasth3/tt-metal .*|cd $T \|\| exit 2|" -e "s|^P=tt-project; S=.*|S=$T/send.sh|" \
    -e "s|^BOX=yyz2-c21u08; D=.*|BOX=stub-box; D=$T/d|" "$src" > $T/chain.sh
left=$(grep -nE '/home/smarton|/mnt/raid|BOX=yyz2|broker-box/send\.sh' $T/chain.sh | grep -vE '^[0-9]+:[[:space:]]*#')
[ -z "$left" ] || { echo "REFUSED: the copy still names a real path: $left"; exit 2; }
fail=0
chain() { PATH=$T/bin:$PATH bash $T/chain.sh "$@" > $T/out 2>&1; echo $? > $T/rc; }
check() { # <case> <calls wanted> <text wanted in the chain's output>
  got=$(tr '\n' ' ' < $T/calls)
  if [ "$got" = "$2" ] && grep -q "$3" $T/out && [ "$(cat $T/rc)" = 0 ]; then echo "PASS $1: sends so far: $got"
  else echo "FAIL $1: sends so far '$got', wanted '$2' and '$3' with rc 0; rc $(cat $T/rc), output: $(tr '\n' ';' < $T/out | cut -c1-200)"; fail=1; fi
}
chain ca run:true:1:first;  check "1 chain ca, step prefix run" "ca-run1 " "STEP_END run"
chain cb run:true:1:second; check "2 chain cb, the same step prefix" "ca-run1 cb-run1 " "STEP_END run"
chain ca run:true:1:again;  check "3 chain ca again: skipped" "ca-run1 cb-run1 " "STEP run done earlier"
chain cb own:true:1:third;  check "4 chain cb, a new step prefix" "ca-run1 cb-run1 cb-own1 " "STEP_END own"
echo "markers: $(cd $T/d && ls step-*.done | tr '\n' ' ')"
exit $fail
