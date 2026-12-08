#!/bin/bash
# CPU-only: FastH3 submits exabox jobs only to partition bh_wan_machines, on a node that is one of FH_OURS and in
# that partition's sinfo node list (task #1516). fh-submit.sh (login node) and submit.sh (here, before any ssh) end
# every other call with one "[fh-guard] refused" line and exit 75, and sbatch is never called.
set -u
X=$(dirname "$(readlink -f "$0")"); S=$(mktemp -d); trap 'rm -rf $S' EXIT; fails=0
mkdir -p $S/bin $S/root/nodes $S/job; echo : > $S/job/job.sh
printf '#!/bin/bash\ncase " $* " in *" -p bh_wan_machines "*) printf "%%s\\n" bh-glx-120-b0{2,3,4,5}u{02,08} | grep -v "^${STUB_GONE:-none}$";; esac\n' > $S/bin/sinfo
printf '#!/bin/bash\necho "$*" >> %s/sbatch.log; echo 1\n' $S > $S/bin/sbatch
for c in squeue scontrol sacct; do printf '#!/bin/bash\n:\n' > $S/bin/$c; done; chmod +x $S/bin/*
sub() { FH_ROOT=$S/root PATH=$S/bin:$PATH bash $X/remote/fh-submit.sh "$@" 2>&1; }
no() {  # <label> <words the line must have> <command...>: exit 75, one line, no sbatch
  local label=$1 want=$2 out rc; shift 2; out=$("$@"); rc=$?
  if [ $rc = 75 ] && [ "$(wc -l <<<"$out")" = 1 ] && [[ $out == *"[fh-guard] refused"*"$want"* ]] && [ ! -e $S/sbatch.log ]; then echo "ok   $label refused"
  else echo "FAIL $label: rc $rc: $out"; fails=1; fi
}
J="--mode device --dir $S/job --trees t --time 10"
no "fh-submit --part bh_110a_sc16" "partition bh_110a_sc16" sub $J --part bh_110a_sc16 --node bh-glx-110-a09u20
no "fh-submit --part bh_sc36_2" "partition bh_sc36_2" sub $J --part bh_sc36_2
no "fh-submit --node bh-glx-110-a09u20" "node bh-glx-110-a09u20" sub $J --node bh-glx-110-a09u20
no "fh-submit --node bh-glx-120-a07u02 (left the partition)" "node bh-glx-120-a07u02" sub $J --node bh-glx-120-a07u02
no "fh-submit --node auto,bh-glx-110-a08u14" "node bh-glx-110-a08u14" sub $J --node auto,bh-glx-110-a08u14
no "fh-submit --check --node bh-glx-110-a09u20" "node bh-glx-110-a09u20" sub --check --mode device --node bh-glx-110-a09u20
no "fh-submit --mode cpu --part bh_110a_sc16" "partition bh_110a_sc16" sub --mode cpu --dir $S/job --time 10 --node bh-glx-110-a08u14 --part bh_110a_sc16
STUB_GONE=bh-glx-120-b04u08 no "fh-submit --node bh-glx-120-b04u08 when sinfo no longer lists it" "not in partition bh_wan_machines" sub $J --node bh-glx-120-b04u08
PATH=$S/bin:$PATH STUB_GONE='.*' no "fh-submit --node bh-glx-120-b04u08 when sinfo gives no list" "sinfo gave no node list" sub $J --node bh-glx-120-b04u08
out=$(sub --guard --node bh-glx-120-b04u08); rc=$?
[ $rc = 0 ] && [[ $out == "[fh-guard] ok: partition bh_wan_machines, node(s) bh-glx-120-b04u08" ]] && echo "ok   fh-submit --guard --node bh-glx-120-b04u08 passes" || { echo "FAIL --guard b04u08: rc $rc: $out"; fails=1; }
out=$(sub --guard); rc=$?; [ $rc = 0 ] && echo "ok   fh-submit --guard (auto) passes" || { echo "FAIL --guard auto: rc $rc: $out"; fails=1; }
# the lists of our nodes hold only nodes of the partition
lists=$(FH_ROOT=$S/root bash -c ". $X/remote/fh-lib.sh; echo \$FH_NODES \$FH_STAGED \$FH_STAGED_PART \$FH_RECHECK \$FH_CPU_ONLY \$FH_SCORE_OK \$FH_SPARE \$FH_FALLBACK \$FH_NAMED; fh_cands; fh_part bh-glx-110-a09u20")
bad=$(tr ' ' '\n' <<<"$lists" | grep -v '^$' | grep -vE '^(bh-glx-120-b0[2345]u0[28]|bh_wan_machines)$')
[ -z "$bad" ] && echo "ok   fh-lib.sh lists only the eight b-row nodes" || { echo "FAIL fh-lib.sh lists: $bad"; fails=1; }
bad=$(grep -v '^#' $X/../harness/bin/fasth3-score-nodes.txt | grep -v '^ *$' | grep -vE '^bh-glx-120-b0[2345]u0[28] +bh_wan_machines$')
[ -z "$bad" ] && echo "ok   fasth3-score-nodes.txt lists no node outside the partition" || { echo "FAIL fasth3-score-nodes.txt: $bad"; fails=1; }
# submit.sh here: refused before any ssh (a stub connection tool that fails the test if it is called)
git init -q $S/w && git -C $S/w -c user.name=t -c user.email=t@t commit -q --allow-empty -m x
mkdir -p $S/lr/tt-project/harness/bin; ln -s $X $S/lr/tt-project/exabox
printf '#!/bin/bash\necho "CONN CALLED $*" >> %s/conn.log\ncase $1 in opts) echo -o x;; *) exit 255;; esac\n' $S > $S/lr/tt-project/harness/bin/fasth3-exabox-conn; chmod +x $S/lr/tt-project/harness/bin/fasth3-exabox-conn
loc() { FH_LOCAL_ROOT=$S/lr bash $X/submit.sh $S/w $S/job/job.sh "$@" 2>&1; }
no "submit.sh --part bh_110a_sc16" "partition bh_110a_sc16" loc --part bh_110a_sc16 --node bh-glx-110-a09u20
no "submit.sh --node bh-glx-110-a09u20" "node bh-glx-110-a09u20" loc --node bh-glx-110-a09u20
no "submit.sh --node bh-glx-120-a07u08" "node bh-glx-120-a07u08" loc --node bh-glx-120-a07u08
! grep -qv ' opts$' $S/conn.log 2>/dev/null && echo "ok   submit.sh made no ssh for a refused call" || { echo "FAIL submit.sh used the connection: $(cat $S/conn.log)"; fails=1; }
exit $fails
