# t1003 notes (worker run 3573)

- Code: ONE commit, head 9bde39f51963bec765f29564c0ce37253c9422ae on origin/ltx-rt 136d5f4bc4a (216 added lines).
  Host tests 136 passed; `ttp checks --target origin/ltx-rt` rc 0 (run dir checks.out); ponytail.json verdict pass.
- Device: chain `chain1003` (detached 19:17 PST 11-28; scripts in tt-project/t1003/, state chain1003.state/.results there).
  Tag `ten` = blx04 job 257 (10 s), then tag `six` (6 s, with the pipeline's own warm requests).
  Output: /home/smarton/fasth3/data/t1003/out/<tag>/results.jsonl, clips/, batch/run.log.
  Table: `python3 tt-project/t1003/table1003.py /home/smarton/fasth3/data/t1003/out/ten/results.jsonl`.
- Next: read the table (LoFi on image jobs, HiFi2 on text, no denoise compile after the first clip of a kind,
  seconds beside #916's 8.98 / 10.21 / 9.36 s); step 5 background pairs with t990/bgstab.py (TOOL in
  /home/smarton/fasth3/private/background-stability/); then `ttp push --detach`, landed note, sulphur note,
  `ttp obligation progress o93`, fasth3-gap-row; then step 7 (10 s text, seeds 0-4; job `ten` already makes the
  text HiFi2/LoFi/dense clips as far as its time goes).
- Reconciled already: #916's 'outside' on the 10 s image cell is the sheet row sol-lx-image-d1's two flagged pairs
  (t974-fl2v-10s s0 1.15, s1 1.68): the sheet pools 9 pairs (mean 1.06, +0.006 px) and the look found no swim.
