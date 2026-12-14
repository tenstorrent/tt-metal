#!/bin/bash
# FastH3 task 1877 (continues task 1843): the finish once tt-project/t1843/probe1843c.sh passes, with no model run.
#   finish1877.sh [RESULT_JSON]
#     exit 0: clip rows read, the ROWS note posted, the reply sent to ltx-rt-mac, NOTES.md committed, hand-off written
#     exit 1: a run has to look (the control has not ended, left no clip, clipcmp failed, a send failed): it says which
# CPU only (clip1843.sh: one rsync from yyz2-d30u08, clipcmp1792.py through fasth3-cpu). No device job, no render.
# Safe to run twice: each send leaves a marker under $M and is skipped when the marker is there.
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-drift/t1843; M=$D/finish1877
ROWS=$D/rows/clip-bf16-vs-fp32.txt; N=$R/tt-project/t1843/NOTES.md
RES=${1:-${TTP_RESULT:-${TTP_RUN_DIR:+$TTP_RUN_DIR/result.json}}}
mkdir -p "$M"; cd $R || exit 1

if ! grep -q "^FINAL" $ROWS 2>/dev/null; then
  bash tt-project/t1843/clip1843.sh > $M/clip1843.out 2>&1; rc=$?
  if [ $rc -ne 0 ]; then
    echo "finish1877: clip1843.sh exit $rc: $(tail -3 $M/clip1843.out | cut -c1-300)"
    [ -s $D/ref-text-s42-bf16/run.log ] && { echo "run.log of the control, last 20 lines:"; tail -20 $D/ref-text-s42-bf16/run.log | cut -c1-240; }
    exit 1
  fi
fi

python3 -I tt-project/t1843/finish1877.py $M ${RES:+$M/result.json} > $M/build.out 2>&1 \
  || { echo "finish1877: $(tail -2 $M/build.out | cut -c1-400)"; exit 1; }

if [ ! -e $M/SENT-note ]; then
  ttp note "$(cat $M/note.txt)" > $M/note.out 2>&1 || { echo "finish1877: the ROWS note failed: $(tail -2 $M/note.out | cut -c1-300)"; exit 1; }
  date -u +%FT%TZ > $M/SENT-note
fi
if [ ! -e $M/SENT-reply ]; then
  ttp note --reply 099500074bcf7011 "$(cat $M/reply.txt)" > $M/reply.out 2>&1 \
    || { echo "finish1877: the reply to ltx-rt-mac failed: $(tail -2 $M/reply.out | cut -c1-300)"; exit 1; }
  date -u +%FT%TZ > $M/SENT-reply
fi
if ! grep -q "task 1877, continues this task" $N; then
  cat $M/section.md >> $N
fi
if [ -n "$(git -C $R status --porcelain --untracked-files=no -- tt-project/t1843/NOTES.md)" ]; then
  tt-project/harness/bin/tp-commit "tt-project: t1843 clip rows of the authors' bf16 control (task 1877)" tt-project/t1843/NOTES.md \
    > $M/commit.out 2>&1 || { echo "finish1877: tp-commit failed: $(tail -2 $M/commit.out | cut -c1-300)"; exit 1; }
fi
[ -n "$RES" ] && cp $M/result.json "$RES"
echo "finish1877: done: $(cut -c1-400 $M/note.txt)"
