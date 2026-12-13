#!/bin/bash
# stage1756.sh: stages task 1756's lane folder on yyz2-d30u08 (files only, no device): the driver (a byte copy of
# task 1749's), the ltx-rt tip 3dba04a274bc as a hard-link copy of the tip tree task 1725 staged (every file of
# models/tt_dit, conftest.py and pytest.ini checked by sha256 against git), the two pictures' inputs with the
# voices, and the job script. Runs on the staged build a29b7b89691c. Safe to run again.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
V=/home/smarton/fasth3/private/voice-ref; C=3dba04a274bc; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
X=$(mktemp -d /tmp/t1756-stage.XXXXXX); trap 'rm -rf $X' EXIT
mkdir -p $X/tree
git -C $R archive $C models/tt_dit conftest.py pytest.ini | tar -x -C $X/tree || { echo "stage: git archive failed"; exit 3; }
( cd $X/tree && find . -type f | sed 's|^\./||' | sort > $X/list && xargs -d '\n' sha256sum < $X/list > $X/want )
timeout 120 $S $BOX "set -e; mkdir -p $Q/in-man $Q/in-woman $Q/out $Q/cwd; cp $T/t1749/drive1749.py $Q/drive1756.py.new; mv $Q/drive1756.py.new $Q/drive1756.py
  [ -e $Q/tree-$C/COMMIT ] || { rm -rf $Q/tree-$C.new; cp -al $T/t1725/tree-$C $Q/tree-$C.new; mv $Q/tree-$C.new $Q/tree-$C; }" || { echo "stage: folder or tree copy failed"; exit 4; }
timeout 120 $S $BOX "cd $Q/tree-$C && xargs -d '\n' sha256sum" < $X/list > $X/got 2>&1
diff $X/got $X/want > /dev/null || { echo "stage: sha mismatch against git $C"; diff $X/got $X/want | head -n 6 | cut -c1-200; exit 5; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $V/set/first.jpg $V/set/last.jpg $V/set/prompt.txt $V/set/voiceA-ref.wav $V/set/voiceB-ref.wav $V/set/voiceA-2nd.wav $BOX:$Q/in-man/ || { echo "stage: man's inputs failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $V/set-woman/first.jpg $V/set-woman/last.jpg $V/set-woman/prompt.txt $V/set/voiceA-ref.wav $V/set/voiceB-ref.wav $V/set/voiceA-2nd.wav $BOX:$Q/in-woman/ || { echo "stage: woman's inputs failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $P/t1756/job1756.sh $BOX:$Q/ || { echo "stage: job script failed"; exit 4; }
( cd $V/set && sha256sum first.jpg last.jpg prompt.txt voiceA-ref.wav voiceB-ref.wav voiceA-2nd.wav | sed 's|  |  in-man/|'; cd $V/set-woman && sha256sum first.jpg last.jpg prompt.txt | sed 's|  |  in-woman/|'; cd $V/set && sha256sum voiceA-ref.wav voiceB-ref.wav voiceA-2nd.wav | sed 's|  |  in-woman/|' ) > $X/inwant
timeout 60 $S $BOX "cd $Q && sha256sum $(cut -c67- $X/inwant | tr '\n' ' ')" > $X/ingot 2>&1
diff $X/ingot $X/inwant > /dev/null || { echo "stage: inputs differ"; diff $X/ingot $X/inwant | head -n 4 | cut -c1-200; exit 5; }
echo "stage: tree $C $(grep -c . $X/want) files match git; COMMIT $(timeout 25 $S $BOX "cut -c1-12 $Q/tree-$C/COMMIT; cmp $Q/drive1756.py $T/t1749/drive1749.py && echo driver-same; ls $Q | tr '\n' ' '" | tr '\n' ' '); inputs $(grep -c . $X/inwant) files match"
