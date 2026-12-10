#!/bin/bash
# t1700, blx04 side, CPU only: two dry runs with stand-ins, no device, no lane host, no ssh, no lock.
#
# 1. The job body (after tt-project/t1649/dry1649.sh, as task 1656 fitted it):
#      [DRY1700_DIR=<folder>/dry-1700] tt-project/harness/bin/fasth3-cpu bash tt-project/t1700/dry1700.sh 1700 [cases]
#    A throw-away lane folder (DRY1700_DIR, default /home/smarton/fasth3/data/t1700/dry-1700; its last part must be
#    dry-1700) gets a copy of job1700.sh and a stand-in "python" that plays the driver (it opens nothing). The copy
#    differs from the body only by its folder (T=), by the box-bound checks taken out (the host name, the chip
#    holders, the chip count) and by one line more that lets the stand-in's DRY_* lines through the env-file check.
#    The staged tree holds the four code files of commit SHA1700 (default d9649bb06011) that the body's key checks read.
#    The stop loop: A `stop <tag>` and a driver that takes the stop file -> exit 7, no signal to the driver; B SIGTERM
#    to the body and a driver that does not take the stop file -> SIGTERM after 4 s, exit 7; C the driver ends by
#    itself -> DONE, exit 0; D a driver that ignores SIGTERM -> the body sends no SIGTERM (not caught), a SIGUSR1 at
#    8 s, never SIGKILL, and waits for the driver (DONE); E the caller's pipe is gone (a lost ssh) and a stop -> the
#    body still waits and cleans up, exit 7; G a stop before the driver's gate -> 1 skipped counts as stopped, exit 7;
#    F the budget (150 s) ends -> the stop file at 145 s, exit 7. Every case must end with the driver's own exit.
#    The arms (the stand-in's mode `clips` prints the driver's `T1700 keys`, `T1205 clip` and `T1700 sdpa` lines from
#    what the body handed it and leaves the clips' mp4 files): H a blocks run the clock cut after a timed clip -> DONE,
#    said as cut short, and the label is not run again; I a blocks run cut after its warm clip -> exit 7; J a whole
#    blocks run, with 5,6 and with 6; K each of the nine arms with the env file chain1700.sh writes -> DONE, the keys
#    and forwards confirmed, and a done label opens nothing; L a clip arm cut short -> exit 7, sent again -> DONE;
#    M a process that did not read the arm's key -> ROWS FAILED, exit 6; N a clip whose forwards were not the arm's
#    -> exit 6; O an env file that is not the arm's -> refused, exit 3; P a plan, label or budget that is refused,
#    exit 2 (a block token outside the blocks arm, more than 570 s); Q an arm whose key the staged tree does not
#    read -> refused, exit 3.
#    Default cases: "A B C D E G H I J K L M N O P Q F" (F takes 150 s).
#    Not covered (no device): what the pipeline does with the keys; drive_flash1700.py's own checks are in
#    selftest1700.py.
#
# 2. The chain:   bash tt-project/t1700/dry1700.sh chain [<scratch folder, default <git worktree>/tmp/dry>]
#    The scratch folder's path must end in /tmp/dry; it is emptied first. chain1700.sh runs with DRY1700=1 and
#    T1700_ROOT=<scratch> (or a folder under it), under `bash -x`, with stand-ins for ssh, rsync, scp and ttp first in
#    PATH that only write down that they were called. Checked: stages j1 j2 j3 pic, e1 pic and e2 pic on yyz2-c21u08 (the arms, their
#    order, labels, plans and env files; e2's scene and seeds) and s1 on yyz2-d30u08 (the default plan, and PLAN1700S, LABEL1700S, LOFI1700);
#    the stock compare with equal hashes (STOCK_EQUAL, the next stage follows), with task 1693's own records when they
#    are on this host, with a different hash (STOCK_DIFFERENT, CHAIN_FAIL stock-differs, no later stage, also when
#    the stage is sent alone) and with a seed's record gone; a stage on the wrong box and the other refusals; that no
#    ssh, rsync, scp, ttp or flock ran (the stand-ins' call file and the traces) and no lock file was made; that the
#    rule files are committed (the guard of the device stages); post1700.sh on made-up records, without a fetch.
set -uo pipefail
n=${1:?1700 (the job body) or chain}
H=$(cd "$(dirname "$0")" && pwd)
keys_of() {  # keys_of <arm> [<LoFi list of the blocks arm>]: the key lines of the arm's env file, one a line
  case $1 in
  stock) ;;
  lofi-56) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6 ;;
  lofi-456) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=4,5,6 ;;
  lofi-3456) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6 ;;
  lofi-last) echo MINIMAX_H3_SDPA_LOFI_FORWARDS=6 ;;
  lr23) printf '%s\n' MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 ;;
  lr23-lofi-56) printf '%s\n' MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 T1700_FORCE_LOFI=5,6 ;;
  lr23-lofi-last) printf '%s\n' MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 T1700_FORCE_LOFI=6 ;;
  blocks) echo T1700_BLOCK_LOFI=${2:-5,6} ;;
  esac
}
ARMS="stock lofi-56 lofi-456 lofi-3456 lofi-last lr23 lr23-lofi-56 lr23-lofi-last blocks"
CA=mos-n243-f6-t
CB=sc1s-n243-f6-t   # the second scene (stage e2)

if [ "$n" = chain ]; then
  G=$(git -C "$H" rev-parse --show-toplevel) || { echo "DRY: no git worktree at $H"; exit 3; }
  R=${2:-$G/tmp/dry}
  case $R in /*/tmp/dry) rm -rf "$R" ;; *) echo "the scratch folder: an absolute path that ends in /tmp/dry, not $R"; exit 2 ;; esac
  mkdir -p $R/shim $R/log $R/postlog || exit 3
  for t in ssh rsync scp ttp; do
    printf '#!/bin/bash\necho "$(basename "$0") $*" >> %s/shim/CALLS\nexit 99\n' "$R" > $R/shim/$t; chmod +x $R/shim/$t
  done
  CH=$H/chain1700.sh; ST=$H/selftest1700.py; C21=yyz2-c21u08; D30=yyz2-d30u08; miss=0
  BK=a29b7b89691c; E="[0-9a-f]{12}-$BK\\.env"; B3="$CA-s44,$CA-s42,$CA-s43"; PL="w$CA-s44,$B3"
  FL=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py
  echo "DRY: chain $CH sha256 $(sha256sum < $CH | cut -c1-12), scratch $R"
  ok() { echo "DRY: ok chain $*"; }
  no() { miss=1; echo "DRY: miss chain $*"; }
  chain() {  # chain <name> <scratch root> <lane> <rc> [VAR=value ...] -- <stage>...: output and trace in $R/log/<name>.*
    local name=$1 root=$2 box=$3 want=$4 rc; shift 4
    local -a ev=(); while [ "$1" != -- ]; do ev+=("$1"); shift; done; shift
    env -u SHA1700 -u BUILD1700 -u LOFI1700 -u PLAN1700S -u LABEL1700S -u REF1700 -u MAXJOBS1700 -u RETRY1700 -u X1700 -u SEEDS1700B \
      -u INPLACE1700 -u KSRC_FIX1700 -u LOCKMAX1700 PATH=$R/shim:$PATH DRY1700=1 T1700_ROOT=$root BOX1700=$box ${ev[@]+"${ev[@]}"} \
      bash -x $CH "$@" > $R/log/$name.out 2> $R/log/$name.trace < /dev/null; rc=$?
    if [ $rc = $want ]; then ok "$name: rc $rc of ${ev[*]+${ev[*]} }BOX1700=$box chain1700.sh $*"
    else no "$name: rc $rc, not $want, of ${ev[*]+${ev[*]} }BOX1700=$box chain1700.sh $*: $(tail -n 2 $R/log/$name.out | cut -c1-200 | tr '\n' '|')"; fi
  }
  has() {  # has <file> <what> <regex>...: every regex is in the file
    local f=$1 what=$2 x; shift 2
    for x in "$@"; do grep -qE -- "$x" $f || { no "$what: ${f#$R/} lacks: $x"; return; }; done
    ok "$what"
  }
  hasnot() {  # hasnot <file> <what> <regex>...: no regex is in the file
    local f=$1 what=$2 x; shift 2
    for x in "$@"; do ! grep -qE -- "$x" $f || { no "$what: ${f#$R/} has: $x"; return; }; done
    ok "$what"
  }
  same() { if [ "$2" = "$3" ]; then ok "$1"; else no "$1: got '$2', not '$3'"; fi; }  # same <what> <got> <want>
  envfiles() {  # envfiles <name> <scratch root> <LoFi list of the blocks arm>: the env files the chain wrote, line by line
    local name=$1 root=$2 bl=$3 a f k bad= fixed
    k=$(sed -n "s/^stock-\([0-9a-f]\{12\}\)-$BK\.env:.*/\1/p" $R/log/$name.out | head -n 1)
    fixed="^(T1593_TREE=tree-$k|T1700_BUILD=$BK|T1588_BUILD=1)\$"
    for a in $ARMS; do
      f=$root/stage/small/tasks/$a-$k-$BK.env
      [ -s $f ] && [ "$(grep -cE "$fixed" $f)" = 3 ] && [ "$(grep -vE "$fixed" $f | tr '\n' ' ')" = "$(keys_of $a $bl | tr '\n' ' ')" ] || bad="$bad $a"
    done
    if [ -z "$bad" ] && [ -n "$k" ]; then ok "$name: the nine env files (tree-$k, build $BK) hold each arm's keys and no other key"
    else no "$name: env file not as the arm's keys:$bad (tree key '$k')"; fi
  }
  # static: a job's budget is what is left of 570 s from the moment the lock was got, and nothing else is ever sent
  same "static: the one budget sent to job1700.sh is what is left of 570 s" \
    "$(grep -cF 'left=$((570 - ($(date +%s) - t0)))' $CH):$(grep -cE 'job1700\.sh flash \$bt \$left ' $CH):$(grep -cE 'job1700\.sh flash [^<]' $CH)" 1:1:1

  # 1. the clip stages and the picture stage on yyz2-c21u08, the blocks stage on yyz2-d30u08; no record anywhere
  chain main $R $C21 0 -- j1 j2 j3 pic
  M=$R/log/main.out
  has $M "main: each clip stage is one job under one lock on $C21" "DRY j1 on $C21: one job under one lock, arms in this order" \
    "DRY j2 on $C21: one job under one lock, arms in this order" "DRY j3 on $C21: one job under one lock, arms in this order"
  same "main: the arms, their order, labels and env files (stage j1, j2, j3), each with the plan w s44, s44, s42, s43" \
    "$(grep -oE "job1700\.sh flash <tag>-[a-z0-9-]+ <s left of 570> [a-z0-9-]+ $PL [a-z0-9-]+-$E" $M \
      | sed -E "s/.*flash <tag>-([a-z0-9-]+) <s left of 570> ([a-z0-9-]+) [^ ]+ ([a-z0-9-]+)-[0-9a-f]{12}-$BK\.env/\2:\1:\3/" | tr '\n' ' ')" \
    "fl1700a-stock:stock:stock fl1700a-lofi-56:lofi-56:lofi-56 fl1700b-lr23:lr23:lr23 fl1700b-lr23-lofi-56:lr23-lofi-56:lr23-lofi-56 fl1700c-lofi-last:lofi-last:lofi-last fl1700c-lr23-lofi-last:lr23-lofi-last:lr23-lofi-last "
  envfiles main $R 5,6
  has $M "main: without a record the stock compare is named, with task 1693's stock as the other side" \
    "DRY j1: no record under .* so the stock compare is only named: stockeq1700\.py [^ ]+/out/fl1700a-stock fl1700a-stock $CA /home/smarton/fasth3/data/t1693/out/fl1693a-stock fl1693a-stock > [^ ]+/post/STOCK-EQ\.txt"
  same "main: the picture rows, each arm against fl1700a-stock, seeds 44 42 43" \
    "$(grep -oE 'DRY pic: T1700_SEEDS="44 42 43" rows1700\.sh [a-z0-9-]+ [a-z0-9-]+ [a-z0-9-]+' $M | awk '{print $7 ":" $8 ":" $9}' | tr '\n' ' ')" \
    "fl1700a-lofi-56:fl1700a-stock:$CA fl1700b-lr23:fl1700a-stock:$CA fl1700b-lr23-lofi-56:fl1700a-stock:$CA fl1700c-lofi-last:fl1700a-stock:$CA fl1700c-lr23-lofi-last:fl1700a-stock:$CA "
  has $M "main: the end line" "CHAIN_DONE j1 j2 j3 pic on $C21\$"
  if grep -q 'has no commit' $M; then no "main: the rule files are not committed in $G ($(grep -c 'has no commit' $M) lines 'has no commit'): commit tt-project/t1700, then run this again"
  else ok "main: the rule files are committed (the guard of the device stages says nothing)"; fi
  chain s1 $R $D30 0 -- s1
  has $R/log/s1.out "s1: one process on $D30, blocks A C E F A C E F of s44, s42, s43, the warm clip in the first" \
    "DRY s1 on $D30: one job under one lock, one process" \
    "job1700\.sh flash <tag>-blocks <s left of 570> fl1700s-blocks bA,w$CA-s44,$B3,bC,$B3,bE,$B3,bF,$B3,bA,$B3,bC,$B3,bE,$B3,bF,$B3 blocks-$E" \
    "blocks in order: A C E F A C E F; the LoFi forwards of blocks C and D: 5,6; of E: 4,5,6; of F: 3,4,5,6\$" "CHAIN_DONE s1 on $D30\$"
  envfiles s1 $R 5,6
  chain s1b $R/s1b $D30 0 "PLAN1700S=A D C B A" LABEL1700S=fl1700t-blocks LOFI1700=6 -- s1
  has $R/log/s1b.out "s1b: PLAN1700S, LABEL1700S and LOFI1700 are taken" \
    "job1700\.sh flash <tag>-blocks <s left of 570> fl1700t-blocks bA,w$CA-s44,$B3,bD,$B3,bC,$B3,bB,$B3,bA,$B3 blocks-$E" \
    "blocks in order: A D C B A; the LoFi forwards of blocks C and D: 6; of E: 4,5,6; of F: 3,4,5,6\$" "CHAIN_DONE s1 on $D30\$"
  envfiles s1b $R/s1b 6
  # 1b. task 1700's own stages: e1 (stock, E, F; the stock compare is named), e2 (the second scene, no stock compare)
  chain e1 $R/e1 $C21 0 -- e1 pic
  M=$R/log/e1.out
  has $M "e1: one job under one lock on $C21" "DRY e1 on $C21: one job under one lock, arms in this order"
  same "e1: stock, arm E and arm F in this order, their labels and env files, each with the plan w s44, s44, s42, s43" \
    "$(grep -oE "job1700\.sh flash <tag>-[a-z0-9-]+ <s left of 570> [a-z0-9-]+ $PL [a-z0-9-]+-$E" $M \
      | sed -E "s/.*flash <tag>-([a-z0-9-]+) <s left of 570> ([a-z0-9-]+) [^ ]+ ([a-z0-9-]+)-[0-9a-f]{12}-$BK\.env/\2:\1:\3/" | tr '\n' ' ')" \
    "fl1700a-stock:stock:stock fl1700a-lofi-456:lofi-456:lofi-456 fl1700a-lofi-3456:lofi-3456:lofi-3456 "
  envfiles e1 $R/e1 5,6
  has $M "e1: without a record the stock compare is named, with task 1693's stock as the other side" \
    "DRY e1: no record under .* so the stock compare is only named: stockeq1700\.py [^ ]+/out/fl1700a-stock fl1700a-stock $CA /home/smarton/fasth3/data/t1693/out/fl1693a-stock fl1693a-stock > [^ ]+/post/STOCK-EQ\.txt"
  same "e1: the picture rows, E and F against fl1700a-stock, seeds 44 42 43" \
    "$(grep -oE 'DRY pic: T1700_SEEDS="[0-9 ]+" rows1700\.sh [a-z0-9-]+ [a-z0-9-]+ [a-z0-9-]+' $M | sed -E 's/.*SEEDS="([0-9 ]+)" rows1700\.sh ([^ ]+) ([^ ]+) ([^ ]+)/\2:\3:\4:\1/' | tr '\n' '|')" \
    "fl1700a-lofi-456:fl1700a-stock:$CA:44 42 43|fl1700a-lofi-3456:fl1700a-stock:$CA:44 42 43|"
  has $M "e1: the end line" "CHAIN_DONE e1 pic on $C21\$"
  chain e2 $R/e2 $C21 0 -- e2 pic
  M=$R/log/e2.out
  has $M "e2: one job under one lock on $C21" "DRY e2 on $C21: one job under one lock, arms in this order"
  same "e2: stock, C, E and F of the second scene in this order, their labels and env files, each with the plan w s44, s44, s42" \
    "$(grep -oE "job1700\.sh flash <tag>-[a-z0-9-]+ <s left of 570> [a-z0-9-]+ w$CB-s44,$CB-s44,$CB-s42 [a-z0-9-]+-$E" $M \
      | sed -E "s/.*flash <tag>-([a-z0-9-]+) <s left of 570> ([a-z0-9-]+) [^ ]+ ([a-z0-9-]+)-[0-9a-f]{12}-$BK\.env/\2:\1:\3/" | tr '\n' ' ')" \
    "fl1700d-stock:stock:stock fl1700d-lofi-56:lofi-56:lofi-56 fl1700d-lofi-456:lofi-456:lofi-456 fl1700d-lofi-3456:lofi-3456:lofi-3456 "
  envfiles e2 $R/e2 5,6
  hasnot $M "e2: no stock compare and no clip of the first scene" "stockeq1700" "STOCK-EQ" "$CA"
  same "e2: the picture rows, C, E and F against fl1700d-stock on the second scene, seeds 44 42" \
    "$(grep -oE 'DRY pic: T1700_SEEDS="[0-9 ]+" rows1700\.sh [a-z0-9-]+ [a-z0-9-]+ [a-z0-9-]+' $M | sed -E 's/.*SEEDS="([0-9 ]+)" rows1700\.sh ([^ ]+) ([^ ]+) ([^ ]+)/\2:\3:\4:\1/' | tr '\n' '|')" \
    "fl1700d-lofi-56:fl1700d-stock:$CB:44 42|fl1700d-lofi-456:fl1700d-stock:$CB:44 42|fl1700d-lofi-3456:fl1700d-stock:$CB:44 42|"
  has $M "e2: the end line" "CHAIN_DONE e2 pic on $C21\$"
  chain e2s $R/e2s $C21 0 SEEDS1700B=44 -- e2 pic
  has $R/log/e2s.out "e2s: SEEDS1700B=44 is taken (the plan and the picture rows have seed 44 alone)" \
    "job1700\.sh flash <tag>-stock <s left of 570> fl1700d-stock w$CB-s44,$CB-s44 stock-$E" \
    "DRY pic: T1700_SEEDS=\"44\" rows1700\.sh fl1700d-lofi-3456 fl1700d-stock $CB\$"
  chain launch $R/launch $C21 0 -- e1 pic e2 pic
  same "launch: e1 pic e2 pic, the launch of RUN.md: the pairs of the first pic, then of the second (each pair once a stage), and the end line" \
    "$(grep -oE 'DRY pic: T1700_SEEDS="[0-9 ]+" rows1700\.sh [a-z0-9-]+' $R/log/launch.out | sed -E 's/.* rows1700\.sh fl1700//' | tr '\n' ' '):$(grep -cE "CHAIN_DONE e1 pic e2 pic on $C21\$" $R/log/launch.out)" \
    "a-lofi-456 a-lofi-3456 a-lofi-456 a-lofi-3456 d-lofi-56 d-lofi-456 d-lofi-3456 :1"

  # 2. the stock compare. The made-up records hold task 1693's 16-hex prefixes, so the other side is a folder that is
  #    not there (stockeq1700.py then compares with the prefixes it keeps); eq93 takes 1693's own records, full length, after stage e1.
  HASHES='^s(44|42|43) (latent|frames|audio) (equal|DIFFERENT) +1700 [0-9a-f]{16,64} +1693 [0-9a-f]{16,64} '
  python3 -I -B $ST --make-stock $R/eq/out fl1700a-stock same > $R/log/make-eq.out 2>&1 || no "eq: selftest1700.py --make-stock failed"
  chain eq $R/eq $C21 0 REF1700=$R/eq/no-1693/fl1693a-stock -- j1 j2
  has $R/log/eq.out "eq: equal hashes read STOCK_EQUAL and stage j2 follows" "j1: this stock against task 1693's stock: STOCK_EQUAL " "DRY j2 on $C21" "CHAIN_DONE j1 j2 on $C21\$"
  same "eq: STOCK-EQ.txt starts with the verdict and has both hashes of each seed" \
    "$(head -n 1 $R/eq/post/STOCK-EQ.txt 2> /dev/null):$(grep -cE "$HASHES" $R/eq/post/STOCK-EQ.txt 2> /dev/null):$(grep -c ' DIFFERENT ' $R/eq/post/STOCK-EQ.txt 2> /dev/null)" STOCK_EQUAL:6:0
  S93=/home/smarton/fasth3/data/t1693/out/fl1693a-stock
  if [ -s $S93/fl1693a-stock-$CA-s44.json ] && [ -s $S93/fl1693a-stock-$CA-s42.json ] && [ -s $S93/fl1693a-stock-$CA-s43.json ]; then
    mkdir -p $R/eq93/out/fl1700a-stock
    for s in 44 42 43; do cp $S93/fl1693a-stock-$CA-s$s.json $R/eq93/out/fl1700a-stock/fl1700a-stock-$CA-s$s.json; done
    chain eq93 $R/eq93 $C21 0 -- e1 pic
    has $R/log/eq93.out "eq93: after stage e1 the stock compare is run and stage pic follows" "e1: this stock against task 1693's stock: STOCK_EQUAL " "CHAIN_DONE e1 pic on $C21\$"
    same "eq93: task 1693's own records under this task's label read STOCK_EQUAL against $S93, frames and audio at 64 hex" \
      "$(head -n 1 $R/eq93/post/STOCK-EQ.txt 2> /dev/null):$(grep -cE "^s(44|42|43) frames equal .*\(64 hex compared; from 1693's record\)" $R/eq93/post/STOCK-EQ.txt 2> /dev/null):$(grep -cE "^s(44|42|43) audio equal .*\(64 hex compared; from 1693's record\)" $R/eq93/post/STOCK-EQ.txt 2> /dev/null)" STOCK_EQUAL:3:3
  else
    echo "DRY: -- chain eq93: task 1693's stock records are not on this host ($S93), the full-length compare is not run"
  fi
  python3 -I -B $ST --make-stock $R/diff/out fl1700a-stock diff > $R/log/make-diff.out 2>&1 || no "diff: selftest1700.py --make-stock failed"
  chain diff $R/diff $C21 1 REF1700=$R/diff/no-1693/fl1693a-stock -- j1 j2
  has $R/log/diff.out "diff: one different hash reads STOCK_DIFFERENT and the chain fails" "j1: this stock against task 1693's stock: STOCK_DIFFERENT " \
    "^s42 frames DIFFERENT " "CHAIN_FAIL stock-differs: STOCK_DIFFERENT: .*; no later stage runs\$"
  hasnot $R/log/diff.out "diff: no later stage after STOCK_DIFFERENT" "DRY j2 on" "stage j2" "CHAIN_DONE"
  same "diff: STOCK-EQ.txt starts with the verdict and has both hashes of each seed" \
    "$(head -n 1 $R/diff/post/STOCK-EQ.txt 2> /dev/null):$(grep -cE "$HASHES" $R/diff/post/STOCK-EQ.txt 2> /dev/null):$(grep -c ' DIFFERENT ' $R/diff/post/STOCK-EQ.txt 2> /dev/null)" STOCK_DIFFERENT:6:1
  for st in j2 j3; do
    chain diff-$st $R/diff $C21 1 -- $st
    has $R/log/diff-$st.out "diff-$st: sent alone after STOCK_DIFFERENT, stage $st is not run" "CHAIN_FAIL stock-differs: [^ ]+/post/STOCK-EQ\.txt says STOCK_DIFFERENT, so stage $st is not run"
    hasnot $R/log/diff-$st.out "diff-$st: no job is named" "DRY $st on" "CHAIN_DONE"
  done
  mkdir -p $R/gone/out && cp -r $R/eq/out/fl1700a-stock $R/gone/out/ && rm -f $R/gone/out/fl1700a-stock/fl1700a-stock-$CA-s43.json
  chain gone $R/gone $C21 1 REF1700=$R/gone/no-1693/fl1693a-stock -- j1 j2
  has $R/log/gone.out "gone: a seed without a record reads STOCK_MISSING and the chain fails" "j1: this stock against task 1693's stock: STOCK_MISSING " "CHAIN_FAIL stock-missing"
  hasnot $R/log/gone.out "gone: no later stage after STOCK_MISSING" "DRY j2 on" "CHAIN_DONE"
  chain diff-e1 $R/diff $C21 1 REF1700=$R/diff/no-1693/fl1693a-stock -- e1 pic e2 pic
  has $R/log/diff-e1.out "diff-e1: stage e1 has the same gate: STOCK_DIFFERENT and the chain fails" "e1: this stock against task 1693's stock: STOCK_DIFFERENT " \
    "CHAIN_FAIL stock-differs: STOCK_DIFFERENT: .*; no later stage runs\$"
  hasnot $R/log/diff-e1.out "diff-e1: no later stage after STOCK_DIFFERENT" "DRY pic" "DRY e2 on" "CHAIN_DONE"

  # 3. refusals: a stage on the wrong box, and the values the chain does not take
  for st in j1 j2 j3 e1 e2; do
    chain box-$st $R/ref $D30 2 -- $st
    has $R/log/box-$st.out "box-$st: stage $st refuses $D30" "CHAIN_FAIL stage $st runs on $C21 only, not on $D30: nothing sent\$"
  done
  chain box-s1 $R/ref $C21 2 -- s1
  has $R/log/box-s1.out "box-s1: stage s1 refuses $C21" "CHAIN_FAIL stage s1 runs on $D30 only, not on $C21: nothing sent\$"
  chain box-mix $R/ref $C21 2 -- j1 s1
  hasnot $R/log/box-mix.out "box-mix: a stage of the other box later in the list stops the chain before stage j1" "DRY j1 on"
  chain lofi4 $R/ref $D30 2 LOFI1700=4 -- s1
  has $R/log/lofi4.out "lofi4: LOFI1700 is 5,6 or 6" "CHAIN_FAIL LOFI1700 is 5,6 or 6, not '4'"
  chain plan-g $R/ref $D30 1 "PLAN1700S=A G" -- s1
  has $R/log/plan-g.out "plan-g: a block letter outside A-F" "PLAN1700S is block letters A to F with blanks between, not 'G'" "CHAIN_FAIL stage s1 on $D30\$"
  chain seedsb $R/ref $C21 2 "SEEDS1700B=44 45" -- e2
  has $R/log/seedsb.out "seedsb: SEEDS1700B outside 44 42 43 is refused before any work" "CHAIN_FAIL SEEDS1700B is one to three of 44 42 43 with blanks between, not '44 45'\$"
  hasnot $R/log/seedsb.out "seedsb: no job is named" "DRY e2 on"
  chain label $R/ref $D30 1 LABEL1700S=fl1700s-stock -- s1
  has $R/log/label.out "label: LABEL1700S ends in -blocks" "LABEL1700S is fl1700<letter>-blocks, not 'fl1700s-stock'" "CHAIN_FAIL stage s1 on $D30\$"
  if git -C "$G" cat-file -e "$BK^{commit}" 2> /dev/null && ! git -C "$G" grep -q MINIMAX_H3_SDPA_LOFI_FORWARDS $BK -- $FL 2> /dev/null; then
    chain nokey $R/ref $C21 1 SHA1700=$BK -- j1
    has $R/log/nokey.out "nokey: a commit that does not read the LoFi key is refused before a job" "CHAIN_FAIL commit [0-9a-f]{40} has no 'MINIMAX_H3_SDPA_LOFI_FORWARDS' in $FL"
    hasnot $R/log/nokey.out "nokey: no job is named" "DRY j1 on"
  else
    echo "DRY: -- chain nokey: commit $BK is not here or reads the LoFi key, the key check of the commit is not run"
  fi

  # 4. post1700.sh on made-up records (selftest1700.py's makers), without a fetch
  for a in "--make-blocks $R/out fl1700s-blocks" "--make-stock $R/out fl1700a-stock same" "--make-clips $R/out dry1700a fl1700a-lofi-56" \
    "--make-clips $R/out dry1700b fl1700b-lr23 fl1700b-lr23-lofi-56"; do
    python3 -I -B $ST $a >> $R/postlog/make.out 2>&1 || no "post: selftest1700.py $a failed"
  done
  for a in "$D30 s1" "$C21 j1" "$C21 j2"; do
    set -- $a
    env PATH=$R/shim:$PATH POST1700_NOFETCH=1 BOX1700=$1 T1700_ROOT=$R bash -x $H/post1700.sh $2 > $R/postlog/$2.out 2> $R/postlog/$2.trace < /dev/null
    same "post $2: rc and end line" "$?:$(tail -n 1 $R/postlog/$2.out | sed 's/^[0-9:]* EST //')" "0:POST_END $2$([ $2 != s1 ] || echo ' fl1700s-blocks')"
  done
  has $R/post/SEC-fl1700s-blocks.txt "post s1: the blocks table (means, savings against A, per-block rows, the dense check, the clips left out)" \
    "^clips left out of the means \(8 of 25\):" "^jobs of the steady clips: dry1700s: one job" "^means over the steady clips" \
    "^saving against A " "^  B +13\.450 against 14\.400: saves \+0\.950 s" "^  C +13\.760 against 14\.400: saves \+0\.640 s" \
    "^  D +12\.810 against 14\.400: saves \+1\.590 s" "^blocks in the order run" "^ *forwards per block:" "^  D2 +n=2 .* L +[0-9.]+ L " \
    "^dense forwards over 10 ms from A's: none"
  has $R/post/AB-fl1700s-blocks.txt "post s1: fasth3_ab.py's table of the same records" "^\| A \| " "^\| D \| "
  if [ -s $R/post/RECON-fl1700s-blocks-A-D.json ] && [ -e $R/post/RECON-fl1700s-blocks-A-D.txt ] && [ ! -s $R/post/RECON-fl1700s-blocks-A-D.err ]; then
    ok "post s1: the reconcile input of A against D is there and fasth3-reconcile read it"
  else no "post s1: the reconcile files of A against D (RECON-fl1700s-blocks-A-D.json, .txt, .err)"; fi
  has $R/post/SEC-j1.txt "post j1: lofi-56 against stock, one job" "^jobs of the steady clips: dry1700a: one job" "^  LOFI56 +13\.760 against 14\.400: saves \+0\.640 s"
  has $R/post/SEC-j2.txt "post j2: against stage j1's stock the table says MIXED jobs" "^jobs of the steady clips: dry1700a, dry1700b: MIXED" \
    "^  LR23 +13\.450 against 14\.400: saves \+0\.950 s" "^  LR23LOFI56 +12\.810 against 14\.400: saves \+1\.590 s"
  has $R/post/SEC-j2-own.txt "post j2: the stage's own two arms, one job" "^jobs of the steady clips: dry1700b: one job" "^  LR23LOFI56 +12\.810 against 13\.450: saves \+0\.640 s"

  # 5. nothing left the host and no lock was touched
  if [ -e $R/shim/CALLS ]; then no "a stand-in was called: $(head -n 3 $R/shim/CALLS | tr '\n' '|')"; else ok "no ssh, rsync, scp or ttp was called by name (the stand-ins' call file is not there)"; fi
  X='^\++ ((nice|ionice|timeout|exec|command|env)( [^ ]+){0,6} )?([^ =]*/)?(ssh|rsync|scp|flock|ttp)( |$)'
  if grep -nE "$X" $R/log/*.trace $R/postlog/*.trace > $R/log/RAN 2> /dev/null; then no "a trace has an ssh, rsync, scp, flock or ttp command: $(head -n 2 $R/log/RAN | cut -c1-200 | tr '\n' '|')"
  else ok "no ssh, rsync, scp, flock or ttp command in the $(ls $R/log/*.trace $R/postlog/*.trace | grep -c .) traces ($(cat $R/log/*.trace $R/postlog/*.trace | grep -c .) lines)"; fi
  if grep -nE '^\++ (bash )?[^ ]*/(fetch|rows|rowslane|rowswait|pack|undo|stagebuild|post|job|qual)1700\.sh( |$)' $R/log/*.trace > $R/log/RAN2 2> /dev/null; then
    no "the dry chain started a helper script: $(head -n 2 $R/log/RAN2 | cut -c1-200 | tr '\n' '|')"
  else ok "the dry chain started none of its helper scripts"; fi
  same "no lock file under the scratch folder" "$(find $R -name '*.lock' | grep -c .)" 0
  echo "DRY: chain $([ $miss = 0 ] && echo all ok || echo MISS)"
  exit $miss
fi

CASES=${2:-A B C D E G H I J K L M N O P Q F}
case $n in
  1700) DIFFS=3:2; TREE=tree-a29b7b89691c; DRVIN=drive_flash1700.py ;;   # the lane's checkout and the staged driver the body copies
  *) echo "1700 (the job body) or chain; the other bodies: tt-project/t1649/dry1649.sh"; exit 2 ;;
esac
D=${DRY1700_DIR:-/home/smarton/fasth3/data/t1700/dry-$n}; BODY=${DRY_BODY:-$H/job$n.sh}
case $D in /*/dry-1700) rm -rf "$D" ;; *) echo "DRY1700_DIR: an absolute folder whose last part is dry-1700, not $D"; exit 2 ;; esac
echo "DRY: $n body $BODY sha256 $(sha256sum < $BODY | cut -c1-12)"
miss=0
# static: nothing in the body can send SIGKILL, and the driver is signalled in two places only (TERM, USR1)
if grep -nE 'kill +-(9|KILL|s +KILL)|timeout +-|p[k]ill|kill[a]ll' $BODY; then miss=1; echo "DRY: miss $n static: a SIGKILL or timeout line";
elif [ "$(grep -cE 'kill -(TERM|USR1) \$PID' $BODY)" != 2 ]; then miss=1; echo "DRY: miss $n static: signal lines to the driver";
else echo "DRY: ok $n static: no SIGKILL, no timeout, the driver gets TERM and USR1 only"; fi
NOKEY=tree-0000000000aa; NOSET=tree-0000000000ab   # staged trees that do not read the LoFi key / have no fidelity setter
for w in $TREE tt-metal $NOKEY $NOSET; do mkdir -p $D/$w/models/tt_dit/tests/models/minimax_h3 || exit 3; echo ${TREE#tree-}0000 > $D/$w/COMMIT; done
echo a29b7b89691c > $D/$TREE/BUILD
mkdir -p $D/bin $D/in/frames $D/models/minimax-h3 $D/models/flash/fl2va_bf16 $D/models/lightx2v-h3-turbo $D/venv/bin $D/tasks \
  $D/build-f1d42f712847/ttnn/ttnn $D/build-f1d42f712847/build_Release/lib $D/build-a29b7b89691c/ttnn/ttnn $D/tt-metal/ttnn/ttnn || exit 3
for b in build-f1d42f712847 build-a29b7b89691c tt-metal; do echo stub > $D/$b/ttnn/ttnn/_ttnn.so; done
# the code files the body's key checks read, from the commit the chain stages
SHA=${SHA1700:-d9649bb06011}; PIPE=models/tt_dit/pipelines/minimax_h3; TFM=models/tt_dit/models/transformers/minimax_h3
for w in $TREE $NOKEY $NOSET; do mkdir -p $D/$w/$PIPE $D/$w/$TFM || exit 3; done
for f in $PIPE/pipeline_minimax_h3_flash.py $PIPE/pipeline_minimax_h3.py $PIPE/policy.py $TFM/transformer_minimax_h3.py; do
  git -C "$H" show $SHA:$f > $D/$TREE/$f 2> /dev/null && [ -s $D/$TREE/$f ] \
    || { echo "DRY: miss $n: commit $SHA has no $f here (the arms' key checks read the commit's files)"; exit 3; }
  cp $D/$TREE/$f $D/$NOKEY/$f && cp $D/$TREE/$f $D/$NOSET/$f || exit 3
done
grep -v MINIMAX_H3_SDPA_LOFI_FORWARDS $D/$TREE/$PIPE/pipeline_minimax_h3_flash.py > $D/$NOKEY/$PIPE/pipeline_minimax_h3_flash.py
grep -v 'def set_sdpa_matmul_fidelity' $D/$TREE/$TFM/transformer_minimax_h3.py > $D/$NOSET/$TFM/transformer_minimax_h3.py
# 1591: its own lane check (two lines) goes; 1612 and 1637 pick the lane folder by host name: any other host gets the dry folder
sed -E -e "s#^T=[^;]*;#T=$D;#" -e '/^\[ "\$\(hostname -s( \| tr A-Z a-z)?\)" = /d' -e '/not started, the chips are held:/d' \
  -e '/^\[ "\$N" = 32 \] \|\| /d' -e '/^n=\$\(chips\); \[ "\$n" -ge 32 \] \|\| /d' \
  -e '/^case "\$\(hostname -s\):\$T" in /d' -e '/is no lane of this script/d' \
  -e "s#^ *\*\) echo \"job[0-9]+: this is .*#*) T=$D; LOAD_S=30 ;;#" \
  -e "s#^(  \*\) odd=.*)#  DRY_*=*) EXTRA+=(\"\$l\") ;;\n\1#" $BODY > $D/bin/job$n.sh
gone=$(diff $BODY $D/bin/job$n.sh | grep -c '^<'); new=$(diff $BODY $D/bin/job$n.sh | grep -c '^>')
case $gone:$new in $DIFFS) ;; *) echo "DRY: miss $n the copy differs by $gone/$new lines, not $DIFFS"; exit 1 ;; esac
for f in DONE-small DONE-tree DONE-build DONE-build-a29b7b89691c DONE-venv DONE-check DONE-flash DONE-base DONE-transformer \
  in/cases.json in/prof1637.py in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json \
  models/flash/fl2va_bf16/config.json models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors \
  models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; do : > $D/$f; done
ln -s . $D/t1700; : > $D/READY; : > $D/models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json
echo '# READY1205' > $D/$DRVIN
(cd $D && sha256sum $DRVIN in/prof1637.py > DONE-stage1637 && cp DONE-stage1637 DONE-stage1612) || exit 3
cat > $D/venv/bin/python <<'EOF'
#!/bin/bash
# stand-in for the driver: DRY_MODE file = takes the stop file; term = only SIGTERM; deaf = ignores SIGTERM;
# gate = 2 s of "imports", then the driver's gate: a stop that is there skips the test before the device open;
# clips = the lines drive_flash1700.py logs for the body (its keys as this process got them, a clip line and a
# forwards line a clip) and each clip's mp4 and json, for the first DRY_CLIPS clips of the plan (default: all);
# DRY_UNSET=<key>: the process does not see that key; DRY_SDPA=False: the forwards were not the arm's
end() { echo "T1205 stop: $1"; echo "===== 1 passed in 1.00s ====="; exit 0; }
m=${DRY_MODE:-file}
if [ $m = clips ]; then
  [ -z "${DRY_UNSET:-}" ] || unset "$DRY_UNSET"
  q() { if [ -n "${!1+x}" ]; then printf '"%s"' "${!1}"; else printf null; fi; }
  n=0; while [ $n -lt $((${DRY_RUN_S:-0} * 5)) ]; do sleep 0.2 & wait $!; n=$((n + 1)); done
  line=; sep=
  for k in MINIMAX_H3_SDPA_LOFI_FORWARDS MINIMAX_H3_SDPA_PV_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_AGMM_MODE \
    MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE MINIMAX_H3_LOWRES_UPSCALE T1700_FORCE_LOFI T1700_BLOCK_LOFI; do
    line="$line$sep\"$k\": $(q $k)"; sep=", "
  done
  echo "T1700 keys {$line, \"arm\": \"${T1700_ARM:-}\", \"build\": $(q T1700_BUILD)}"
  blk=; made=0; all=0; declare -A cnt=()
  for k in ${T1205_PLAN//,/ }; do
    case $k in b[A-F]) l=${k#b}; l=${l,,}; cnt[$l]=$((${cnt[$l]:-0} + 1)); blk=$l${cnt[$l]}-; continue ;; esac
    all=$((all + 1)); [ $made -lt ${DRY_CLIPS:-999} ] || continue
    c=$T1205_LABEL-$blk$k; made=$((made + 1))
    echo "T1205 clip $c: {}"; echo "T1700 sdpa $c arm=${T1700_ARM:-} ok=${DRY_SDPA:-True} steps=[] stages=[]"
    : > "$T1205_ROOT/$c.mp4"; echo '{}' > "$T1205_ROOT/$c.json"
  done
  if [ $made = $all ]; then : > "$T1205_ROOT/done"
  else echo "OutOfTime: the deadline, $made of $all clips made" > "$T1205_ROOT/stopped"; echo "T1205 stopped: OutOfTime: the deadline, $made of $all clips made"; fi
  echo "===== 1 passed in 1.00s ====="; exit 0
fi
case $m in deaf) trap '' TERM ;; gate) trap ':' TERM ;; *) trap 'end SIGTERM' TERM ;; esac
trap 'echo "stand-in: stack dump asked"' USR1
if [ $m = gate ]; then
  n=0; while [ $n -lt 10 ]; do sleep 0.2 & wait $!; n=$((n + 1)); done
  if [ -e "$T1205_STOP_FILE" ]; then
    echo "T1205 stopped before the device open: $(head -c 80 "$T1205_STOP_FILE")"; echo "===== 1 skipped in 0.10s ====="; exit 0
  fi
  m=file
fi
n=0
while [ $n -lt $((${DRY_RUN_S:-30} * 5)) ]; do
  sleep 0.2 & wait $!; n=$((n + 1))
  [ $m = file ] && [ -e "$T1205_STOP_FILE" ] && end "stop file: $(head -c 80 "$T1205_STOP_FILE")"
done
: > "$T1205_ROOT/done"; echo "===== 1 passed in 1.00s ====="; exit 0
EOF
chmod +x $D/bin/job$n.sh $D/venv/bin/python
printf 'DRY_MODE=file\n' > $D/tasks/dry-file; printf 'DRY_MODE=term\n' > $D/tasks/dry-term
printf 'DRY_MODE=file\nDRY_RUN_S=3\n' > $D/tasks/dry-done; printf 'DRY_MODE=deaf\nDRY_RUN_S=12\n' > $D/tasks/dry-deaf
printf 'DRY_MODE=gate\n' > $D/tasks/dry-gate; printf 'DRY_MODE=file\nDRY_RUN_S=200\n' > $D/tasks/dry-long
for f in $D/tasks/dry-*; do echo T1593_TREE=$TREE >> $f; done   # job1700.sh: the env file names the staged tree
run() {  # run <case> <tasks file> <tenths of a second after the driver's start> <stop|term|none> <rc> <log has> <log has not> [pipe]
  local c=$1 pid rc t0=$(date +%s) i=0 x=ok o=$D/$1.out l=$D/jobs/dry$1/flash.log drv want=$5
  if [ "${8:-}" = pipe ]; then bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,}-stock wex,ex $2 > >(head -n 1 > $o.pipe) 2> $o &
  else bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,}-stock wex,ex $2 > $o 2>&1 &
  fi
  pid=$!
  while [ ! -e $l ] && [ $i -lt 600 ] && kill -0 $pid 2> /dev/null; do sleep 0.1; i=$((i + 1)); done   # the driver runs: the traps are set
  i=0; while [ $i -lt $3 ]; do sleep 0.1; i=$((i + 1)); done
  case $4 in
    stop) bash $D/bin/job$n.sh stop dry$c >> $o.stop 2>&1 || x="the stop call failed" ;;
    term) kill -TERM $pid ;;
  esac
  wait $pid; rc=$?
  drv=$(ls $D/$TREE/models/tt_dit/tests/models/minimax_h3 $D/tt-metal/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)
  [ $rc = $want ] || x="rc $rc, not $want"
  [ "$drv" = 0 ] || x="the driver copy was left"
  grep -qE '^=+ 1 (passed|skipped)' $l 2> /dev/null && grep -qF "$(tail -n 1 $l)" $D/out/dry-${c,,}-stock/run.log || x="the driver's own end is not in run.log"
  if [ "${8:-}" != pipe ]; then
    grep -qE "$6" $o || x="the log lacks: $6"; grep -qE "$7" $o && x="the log has: $7"
    [ $4 != stop ] || { bash $D/bin/job$n.sh stop dry$c > /dev/null 2>&1; [ $? = 3 ] || x="a second stop did not say 'not running'"; }
  fi
  if [ "$x" = ok ]; then
    echo "DRY: ok $n $c rc $rc, $(($(date +%s) - t0)) s; $(tail -n 1 $l | cut -c1-40); $(grep -oE 'the driver ended [0-9.]+ s after the stop' $o | head -n 1)"
  else
    miss=1; echo "DRY: miss $n $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
tf() {  # tf <file under tasks/> <tree> <arm> <LoFi list of the blocks arm> [<line>...]: the arm's env file as the chain
  # writes it (the tree, the build, the arm's keys, T1588_BUILD=1), then the stand-in's lines
  local f=$D/tasks/$1 w=$2 a=$3 b=$4; shift 4
  { echo T1593_TREE=$w; echo T1700_BUILD=a29b7b89691c; keys_of $a $b; echo T1588_BUILD=1; printf '%s\n' DRY_MODE=clips "$@"; } > $f
}
one() {  # one <case> <label> <plan> <tasks file> <rc> <the output has> [<the output has not>]: one whole job, waited for
  local c=$1 o=$D/$1.out rc x=ok t0=$(date +%s)
  bash $D/bin/job$n.sh flash dry$c ${BUD:-150} $2 $3 $4 > $o 2>&1 < /dev/null; rc=$?
  [ $rc = $5 ] || x="rc $rc, not $5"
  grep -qE -- "$6" $o || x="the log lacks: $6"
  [ -z "${7:-}" ] || ! grep -qE -- "$7" $o || x="the log has: $7"
  [ "$(ls $D/tree-*/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)" = 0 ] || x="the driver copy was left"
  if [ "$x" = ok ]; then
    echo "DRY: ok $n $c rc $rc, $(($(date +%s) - t0)) s; $(grep -aE -- "$6" $o | head -n 1 | sed -E 's/^job1700 [0-9:]+ EST: //' | cut -c1-170)"
  else
    miss=1; echo "DRY: miss $n $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
SA='STOPPED on time( \(rc [0-9]+\))?, send it again: TERMED'
PB="bA,w$CA-s44,$CA-s44,bB,$CA-s44"; PC="w$CA-s44,$CA-s44,$CA-s42"   # three clips each, the warm clip first
CONF="forwards as the arm's name says in 3 clips, NOT in 0, not read in 0"
BAD='FAILED|REFUSED|STOPPED|cut short'
for c in $CASES; do case $c in
  A) run A dry-file 30 stop 7 "$SA" "SIGTERM to pid|SIGUSR1" ;;
  B) run B dry-term 30 term 7 "4 s after the stop file: SIGTERM to pid" "SIGUSR1" ;;
  C) run C dry-done 0 none 0 ": (RESULT )?DONE( |$)" "stopping the driver" ;;
  D) run D dry-deaf 30 term 0 "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid" ;;
  E) run E dry-file 30 term 7 - - pipe ;;
  G) run G dry-gate 5 term 7 "$SA" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  F) run F dry-long 0 none 7 "stopping the driver by its stop file: STOPPED the budget of 150 s" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  H) tf arm-h $TREE blocks 5,6 DRY_CLIPS=2
     one H1 dry-h-blocks $PB arm-h 0 "DONE flash, blocks cut short: 1 timed clips kept and usable as they are, the label is not run again: OutOfTime" "FAILED|REFUSED|STOPPED on time"
     one H2 dry-h-blocks $PB arm-h 0 "DONE flash: dry-h-blocks has timed clips of a blocks run and a blocks run is one process, nothing opened" "start dryH2" ;;
  I) tf arm-i $TREE blocks 5,6 DRY_CLIPS=1
     one I dry-i-blocks $PB arm-i 7 "STOPPED on time, send it again: OutOfTime" "FAILED|REFUSED|cut short|DONE" ;;
  J) tf arm-j $TREE blocks 5,6; tf arm-j6 $TREE blocks 6
     one J1 dry-j-blocks $PB arm-j 0 "DONE flash: dry-j-blocks-a1-$CA-s44\.json dry-j-blocks-a1-w$CA-s44\.json dry-j-blocks-b1-$CA-s44\.json" "$BAD"
     one J2 dry-j6-blocks $PB arm-j6 0 "arm blocks \(dry-j6-blocks\): T1700 keys \{.*\"MINIMAX_H3_LOWRES_STEPS\": \"0\", .*\"T1700_BLOCK_LOFI\": \"6\", \"arm\": \"blocks\".*; $CONF" "$BAD" ;;
  K) for a in $ARMS; do
       tf arm-k-$a $TREE $a 5,6; p=$PC; [ $a != blocks ] || p=$PB
       one K-$a dry-k-$a $p arm-k-$a 0 "arm $a \(dry-k-$a\): T1700 keys \{.*\"arm\": \"$a\", \"build\": \"a29b7b89691c\"\}; $CONF" "$BAD"
       grep -qE "DONE flash: dry-k-$a-" $D/K-$a.out || { miss=1; echo "DRY: miss $n K-$a: no DONE line"; }
     done
     one K-again dry-k-lr23-lofi-56 $PC arm-k-lr23-lofi-56 0 "DONE flash: the timed clips of this plan were there for dry-k-lr23-lofi-56, nothing opened" "start dryK-again" ;;
  L) tf arm-l $TREE lr23-lofi-56 - DRY_CLIPS=2; tf arm-l2 $TREE lr23-lofi-56 -
     one L1 dry-l-lr23-lofi-56 $PC arm-l 7 "STOPPED on time, send it again: OutOfTime: the deadline, 2 of 3 clips made" "FAILED|REFUSED|DONE"
     one L2 dry-l-lr23-lofi-56 $PC arm-l2 0 "DONE flash: dry-l-lr23-lofi-56-" "$BAD" ;;
  M) tf arm-m $TREE lofi-56 - DRY_UNSET=MINIMAX_H3_SDPA_LOFI_FORWARDS; tf arm-m2 $TREE lr23-lofi-56 - DRY_UNSET=T1700_FORCE_LOFI
     tf arm-m3 $TREE lr23 - DRY_UNSET=MINIMAX_H3_LOWRES_SCALE
     one M1 dry-m-lofi-56 $PC arm-m 6 "ROWS FAILED for dry-m-lofi-56 in dryM1: keys are not the arm's \(LOFI_FORWARDS \"5,6\"," "DONE"
     one M2 dry-m-lr23-lofi-56 $PC arm-m2 6 "ROWS FAILED for dry-m-lr23-lofi-56 in dryM2: keys are not the arm's .*FORCE_LOFI \"5,6\"," "DONE"
     one M3 dry-m-lr23 $PC arm-m3 6 "ROWS FAILED for dry-m-lr23 in dryM3: keys are not the arm's .*LOWRES_SCALE \"2/3\"," "DONE"
     [ -s $D/out/dry-m-lofi-56/ROWS-FAILED ] || { miss=1; echo "DRY: miss $n M: no ROWS-FAILED file"; } ;;
  N) tf arm-n $TREE blocks 5,6 DRY_SDPA=False; tf arm-n2 $TREE lr23-lofi-last - DRY_SDPA=False
     one N1 dry-n-blocks $PB arm-n 6 "ROWS FAILED for dry-n-blocks in dryN1: 3 clips ran forwards that are not the arm's" "DONE"
     one N2 dry-n-lr23-lofi-last $PC arm-n2 6 "ROWS FAILED for dry-n-lr23-lofi-last in dryN2: 3 clips ran forwards that are not the arm's" "DONE" ;;
  O) tf arm-o-stock $TREE stock -; tf arm-o-lofi $TREE lofi-56 -; tf arm-o-b4 $TREE blocks 4; tf arm-o-last $TREE lr23-lofi-last -
     tf arm-o-odd $TREE stock - MINIMAX_H3_SDPA_PV_FIDELITY=LoFi
     one O1 dry-o-lr23 $PC arm-o-stock 3 "REFUSED: arm lr23, but the env file arm-o-stock has .*nothing opened" "start dryO1"
     one O2 dry-o-stock $PC arm-o-lofi 3 "REFUSED: arm stock, but the env file arm-o-lofi has .*nothing opened" "start dryO2"
     one O3 dry-o-blocks $PB arm-o-b4 3 "REFUSED: arm blocks, but the env file arm-o-b4 has .*nothing opened" "start dryO3"
     one O4 dry-o-lr23-lofi-56 $PC arm-o-last 3 "REFUSED: arm lr23-lofi-56, but the env file arm-o-last has .*nothing opened" "start dryO4"
     one O5 dry-o-stock $PC arm-o-odd 3 "REFUSED: the env file arm-o-odd has lines no arm of task 1700 may set: 'MINIMAX_H3_SDPA_PV_FIDELITY=LoFi'; nothing opened" "start dryO5" ;;
  P) tf arm-p $TREE stock -; tf arm-p-b $TREE blocks 5,6
     one P1 dry-p-stock bA,$PC arm-p 2 "plan: a block token \(bA..bF\) is the blocks arm's alone" "start dryP1"
     one P2 dry-p-stock $PC,bF arm-p 2 "plan: a block token \(bA..bF\) is the blocks arm's alone" "start dryP2"
     one P3 dry-p-blocks $PC arm-p-b 2 "plan of the blocks arm: it starts with a block token" "start dryP3"
     one P4 dry-p-blocks bG,$PC arm-p-b 2 "plan: tokens of a-z, 0-9 and -, and the block tokens bA..bF" "start dryP4"
     one P5 dry-p-lofi-first $PC arm-p 2 "label must end in -stock, -lofi-56, -lofi-456, -lofi-3456, -lofi-last, -lr23, -lr23-lofi-56, -lr23-lofi-last or -blocks" "start dryP5"
     BUD=571 one P6 dry-p-stock $PC arm-p 2 "budget 150..570 s, never more" "start dryP6" ;;
  Q) tf arm-q-lofi $NOKEY lofi-56 -; tf arm-q-b $NOKEY blocks 5,6; tf arm-q-stock $NOKEY stock -
     tf arm-q-force $NOSET lr23-lofi-56 -; tf arm-q-lr $NOSET lr23 -
     one Q1 dry-q-lofi-56 $PC arm-q-lofi 3 "REFUSED: $NOKEY has no MINIMAX_H3_SDPA_LOFI_FORWARDS in $PIPE/pipeline_minimax_h3_flash\.py: arm lofi-56 would not run what its name says; nothing opened" "start dryQ1"
     one Q2 dry-q-blocks $PB arm-q-b 3 "REFUSED: $NOKEY has no MINIMAX_H3_SDPA_LOFI_FORWARDS in .*: arm blocks would not run what its name says; nothing opened" "start dryQ2"
     one Q3 dry-q-stock $PC arm-q-stock 0 "DONE flash: dry-q-stock-" "$BAD"
     one Q4 dry-q-lr23-lofi-56 $PC arm-q-force 3 "REFUSED: $NOSET has no 'def set_sdpa_matmul_fidelity' in $TFM/transformer_minimax_h3\.py: arm lr23-lofi-56 would not run what its name says; nothing opened" "start dryQ4"
     one Q5 dry-q-lr23 $PC arm-q-lr 0 "DONE flash: dry-q-lr23-" "$BAD" ;;
  *) echo "DRY: miss $n unknown case $c"; miss=1 ;;
esac; done
echo "DRY: $n $([ $miss = 0 ] && echo all ok || echo MISS)"
exit $miss
