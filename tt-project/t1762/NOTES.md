# Task 1762: Flash sparse arm (forward 1 dense, 2-6 sparse, tau 1.25) against stock, still-camera text and first+last

Run 6973 started 07:04 PST 2026-12-13. no_push (measure and read only). Results: /home/smarton/fasth3/private/flash-still/
(RULE.txt, TABLE.md, pairs, frame sheets); large files /home/smarton/fasth3/data/flash-still/.

## State (07:30 PST 12-13)
- RULE.txt written 07:2x PST before any clip (sha256 51aa387c64ab96a4...), copy here. Never rewrite; dated blocks only.
- Box: yyz2-d35u02 is held by Quad's soak (ledger 9894) -> jobs go to yyz2-c21u08 under its shared lock
  (coordinator update 07:15 PST agrees). T=/mnt/raid/smarton/fasth3-c21u08.
- Updates applied: 07:15 PST (msg 5296: block 2 of RULE.txt; frame sheets at 8/60/120/180/240; nothing to the
  serving project; end with `REST flash:`), order o749 (no ex4 prompt; first+last gap from the 77824 row 14.6-15.1 s).
- Obligation o749 due 10:30 PST: `ttp obligation progress o749` every 2 h, `receipt` when the rows are out.

## Step 1: record read (cells fl-s42, fl-s43, fl-s44 are a record read, no new render)
Task 1736, tree a03c58046a92, yyz2-d35u02, hedgehog pictures + short prompt, bucket 77824 (latent 74592 rows + picture
rows; serving pads every 2048). Text pads to 73728: job log "packed sequence 73475 -> bucket 73728, 0 condition rows"
(/home/smarton/fasth3/data/t1739/outC/t1739hf-served/run.log:169); first+last adds the two pictures' condition rows.
P=/home/smarton/fasth3/data/flash-sol/post, F=/home/smarton/fasth3/private/flash-sol. Seeds 42 / 43 / 44, arm | stock:
- seconds (call): 11.39 / 11.42 / 11.75 | 14.93 / 14.63 / 15.06 -> 3.2-3.5 s faster. HOLDS line 1.
- still area (static_frac): 0.672 / 0.685 / 0.630 | 0.702 / 0.715 / 0.710 (valid, far over 10%).
- background ratio_own 1.033 / 1.040 / 0.865 -> HOLDS (<= 1.10). ratio_mean 1.189 / 1.26 / 1.453, mask_iou 0.947/0.949/0.888.
- flicker crf 23, sign text: 0.179 / 0.216 / 0.192 | 0.107 / 0.112 / 0.113; leaves 0.223 / 0.263 / 0.230 | 0.100 / 0.147 / 0.137
  -> MISS line 3 on 3 of 3 (1.6-2.2 x stock). Console as delivered: text 0.20/0.20/0.23, leaves 0.18/0.21/0.19.
- luma at 0/8/24/120: within 0.6 grey levels of stock; one read over (frame 24 seed 42, 0.3 darker vs 0.2 allowed).
- sharpness beside line 4: fur detail f8 1.88/1.82/1.66 | 2.08/2.03/1.81; f24 1.80/1.80/1.81 | 1.94/1.95/1.85 (lower 3 of 3).
- VBench (crf 17): imaging level; motion smoothness lower by ~0.0003 on 3 of 3; background lower by 0.0027 on s44;
  subject lower by 0.0031 on s42. Spread not yet measured.
- stage split arm s42: text enc 0.02 | pic enc 0.16 | set-up 0.75 | 6 fwd 8.95 (first 2.22, then 1.49 each) |
  audio dec 0.06 | video dec 1.39 | call 11.39 (rest 0.06). Stock s42: 0.40 | 0.16 | 0.09 | 12.76 (2.127 each) | 0.06 | 1.38 | 14.93.
- Files: P/RULE-fl1736-sol5d1-vs-fl1736-stock-ex4s-n243-f6-e.txt, P/eq23/EQ-sol5d1.txt, P/after-rows-f.txt,
  F/rows/FL-VBENCH-D-and-S.txt, clips /home/smarton/fasth3/data/flash-sol/out/fl1736-{sol5d1,stock}/.

## Next step (exact)
1. Text job kit in this folder: cases1762.json (3 still-camera prompts st1-st3), drive1762.py / drive1762c.py and
   job1762.sh / job1762c.sh = marked copies of t1712/drive1712.py, t1739/drive1739c.py, t1712/job1712.sh,
   t1739/job1739c.sh with the scenes added to TOKEN and the cases path; chain1762.sh after t1739/flashc1739.sh.
2. Tree on c21u08: t1757/tree-3dba04a274bc holds b81e9c0ca24f (git says so); else t1712/tree-2714361fe8e8 (lacks it).
3. Pre-submit checks, stage, `ttp detach` the chain, note the box and tree, hand off waiting on the chain if long.
4. Meanwhile on blx04 (fasth3-cpu): frame sheets and dark.py/first.py for the first+last record clips.

## 07:30 PST state (run 6973, after compaction 5)
- cases1762.json written (st1 cafe, st2 library, st3 cat on doorstep; locked-off camera, 438-460 chars).
- Kit design: own folder $T/t1762 on yyz2-c21u08 (T=/mnt/raid/smarton/fasth3-c21u08): job1762.sh (from t1712/job1712.sh),
  job1762c.sh (from t1739/job1739c.sh), drive1762.py, drive1762c.py (TOKEN + text-scene assert take st1-st3),
  tasks/ env files (T1593_TREE=tree-3dba04a274bc, T1700_BUILD=a29b7b89691c; arm adds the four Sol keys),
  tree-3dba04a274bc = hard-link copy of t1757's tree. Plan per arm: wst1s-n243-f6-t-s42 then st1-3 x s42,s43.
- Two subagents started 07:31 PST: (A) builds the kit + chain1762.sh (stage, job, fetch); (B) first+last record work
  on blx04 (frame sheets, dark.py, first.py, Console at crf 23, VBench spread list).
- Next: check A's kit (bash -n, diff), pre-submit checks, `ttp detach` the chain; then text rows.
