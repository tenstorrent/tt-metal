# t1099: prompt check of the finished shimmer tables (message id 2142)

Done 06:45 PST 2026-12-01. Records, frame sheets and notes only: no render, no device job, no code change.

Verdict: all six tables stand (dense-table-1086, anchor-1066, stack-1082, lowres-frames-1072, inputs-1079,
turbo-file-1092). Every clip was sent only its case's plain video prompt (hedgehog 1276 characters / 270 tokens,
grocery 1389 / 285, alley 429 / 97); no lock line and no 'Reference sheet' block. Tasks 1079 and 1092 are text jobs.

Output: /home/smarton/fasth3/private/streaming/prompt-check/
- TABLE.txt: the answer, a row a cell, a row a clip looked at, what was read and what was not.
- prompts.jsonl: `tokcount.py` on the two case files (length, sha256, tokens, sheet marks).
- logs.txt: each of the 15 job logs' request lines (token counts, request kind), 225 requests.
- sheets/: 18 sheets of 5 mid-clip stills (`sheet.sh`), sheets.log names the source clip and frames.

Proof used: driver call (CASES[case]["video_prompt"] straight into pipeline()), the pipeline's _build_presentation
(adds only '<Picture i>: ' and vision tokens), and the logged token count of every request = prompt tokens + 8 a
picture + vision tokens (1008 a picture at 1344x768, 768 at 1024x768).

Rerun (CPU only, from another directory, through fasth3-cpu):
  fasth3-cpu python_env/bin/python -I tt-project/t1099/tokcount.py /home/smarton/models/minimax-h3/text_encoder <case files>
  fasth3-cpu tt-project/t1099/sheet.sh <clip.mp4> <out.jpg>

Not read: tasks 1081, 1094 and 1098 (they report their own prompts); where the start and last frame pictures came
from beyond frames.json; the 1079 table's reference rows from task 1068 and Chili's clips.
