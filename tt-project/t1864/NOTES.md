# FastH3 task 1864: add arriving results to the Flash hand-over file

Files: /home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md, copy tt-project/t1858/FLASH-HANDOVER.md.
Notes only: no device job, no code, no push.

## Update 1, 00:50 PST 12-14 (records read 00:40-00:49 PST)

New lines in the file start with `**measured 00:50**`, `**guess 00:50**` or `**not found 00:50**`.

Added:
- Split and item g: ltx-rt tip bd5ff4ccf50e (task 1856, on ltx-rt 00:31 PST 12-14; broker job 066 on yyz2-d30u08);
  serving pin moved 00:32 PST; build key unchanged 7521c0d87053 (item h). Task 1846 still queued.
- Item a: ours against the authors' bf16 run (rows/text4-vs-bf16-forwards.txt); flicker of three clips
  (rows/bf16-flicker/lossless.txt, one-encode.txt, console.txt); task 1843's tables as pointers (notes
  c9c70816f1d40058, d8b917cb2f2d2131, aa444558eea30ad7 on thread a63c65cbf6b9ebc4); task 1859's first bisect table
  (rows/bisect-bf16-groups.md, written 00:47 PST).
- Item b: task 1841 arm B at block 20 of 50 (00:22 PST), arm A moved to yyz2-d26u08 and not started; no compare row;
  the authors' limits from their code (t1841/NOTES.md:252-259).
- Item d: task 1851's rows (job 032, yyz2-c21u08).
- Item j, the voice section's missing list and "Still to come": rewritten.

## Not arrived at 00:49 PST (what a later update adds)

- Task 1792 hedgehog first + last rows: rows/fl4-early-forwards.txt (marker rows/fl4early.made) guessed 01:20-01:35 PST;
  rows/fl4-forwards.txt and rows/bf16-flicker/fl4-*.txt 02:15-02:30 PST; 6-step 04:15-04:30 PST.
- Task 1843: cmp/T-f2-dev-vs-afp32.txt, the b0feed arm (job 074), the six-forward bf16 control (pointers only).
- Task 1841: arm B compare about 03:20 PST, arm A about 09:45 PST.
- Task 1846: once on ltx-rt.

rows/ = /home/smarton/fasth3/data/flash-authors-ref/rows/; cmp/ = /home/smarton/fasth3/data/flash-drift/t1843/cmp/.

## 00:53 PST 12-14: sent and handed off

- Update 1 went to ltx-rt-mac as reply 26219f1702a181f9 on thread a63c65cbf6b9ebc4 (text: tmp/note1.txt, 3,910 characters stored).
- Hand-off: done, with a `continue:` follow-up for update 2. Nothing new had arrived at 00:52 PST
  (no rows/fl4* file, no cmp/T-f2-dev-vs-afp32.txt, ltx-rt tip still bd5ff4ccf50e).
- Next step for update 2: when one of the files of the "Not arrived" list exists, add its rows to both copies of the
  file with lines starting "measured HH:MM", move the matching "Still to come" and missing-list lines, commit with
  tp-commit and reply on the thread.
