"""Task 2082: writes jobS2082.sh from task 2080's jobA2080.sh: a clip list (arm:seed) instead of seeds, HyperFlow 8 only,
task 2082's own folders, task 2080's weight cache read as it is (its leaves exist; no link is made)."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)


src = src.replace("T2080", "T2082").replace("jobA2080", "jobS2082").replace("test_a2080", "test_s2082")
src = src.replace("driveA2080.py", "driveS2082.py").replace("env2080.yaml", "env2082.yaml")
sub("# Task 2080, job A:", "# Task 2082: jobS2082.sh <name> <budget seconds 150..570> <clips arm:seed,...> (HyperFlow 8, driveS2082.py's arms).\n# From task 2080, job A:")
sub("PHASE=${1:?phase hf or lx}; BUDGET=${2:?budget}", "PHASE=${1:?name of the job's folder}; BUDGET=${2:?budget}; CLIPS=${3:?clips arm:seed,...}")
a = src.index("case $PHASE in"); b = src.index("esac\n", a) + 5
src = src[:a] + "ADAPTER=$AD/minimax_h3_hyperflow_8step_v1.0.safetensors\n" + src[b:]
sub("Q=/home/smarton/fasth3/data/t2080; D=$Q/kit; O=$Q/out/$PHASE", "Q=/home/smarton/fasth3/data/t2082; D=$Q/kit; O=$Q/out/$PHASE")
sub("IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   #", "IN=$Q/in; FX=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # task 1785's inputs and the lowered voice; job 432's:")
sub("CACHE=$Q/dit_ours; SRC=/home/smarton/fasth3/data/t2058/dit_ours", "OWNQ=/home/smarton/fasth3/data/t2080; CACHE=$OWNQ/dit_ours   # task 2080's cache: the HyperFlow leaf is there")
sub("$SRC/minimax-h3 $DRV $ENVF $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav $IN/prompt-served.txt",
    "$CACHE/minimax-h3 $DRV $ENVF $FX/anchor-first.png $FX/anchor-last.png $FX/voice.wav $FX/prompt-served.txt \\\n"
    "         $IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/voice-m6p4.wav $IN/prompt-1785.txt")
a = src.index("EAGER=0\n"); b = src.index("fi\n", a) + 3
src = src[:a] + "export MINIMAX_H3_DIT_FSDP=1   # job1785.sh's hf ref cell: fsdp on for ref2va (as served), eager sound decode\nEAGER=1\n" + src[b:]
a = src.index("mkdir -p $Q/cwd $Q/tmp $O $CACHE/minimax-h3"); b = src.index("done\n", a) + 5
src = src[:a] + "mkdir -p $Q/cwd $Q/tmp $O\n" + src[b:]
sub("T2082_MODEL=$PHASE", "T2082_MODEL=hf")
sub("T2082_SEEDS=$SEEDS", "T2082_CLIPS=$CLIPS")
sub("T2082_OWN=$Q", "T2082_OWN=$OWNQ")
a = src.index("  for s in ${SEEDS//,/ }; do"); b = src.index("  done\n", a) + 7
src = src[:a] + '''  for c in ${CLIPS//,/ }; do
    want=$((want + 1)); ok=1; nm=hf8-swap-${c%%:*}-s${c##*:}
    [ -s $O/frames/$nm.yuv ] || ok=0
    grep -q "\\"name\\": \\"$nm\\"" $O/rows.jsonl 2>/dev/null || ok=0
    [ -s $O/sound/$nm-raw.wav ] || ok=0
    n=$((n + ok))
  done
''' + src[b:]
assert "SEEDS" not in src and "$SRC" not in src and "$PRE" not in src, [k for k in ("SEEDS", "$SRC", "$PRE") if k in src]
Path(sys.argv[2]).write_text(src)
print(len(src.splitlines()), "lines")
