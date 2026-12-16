# Task 1946 notes (no_push: records, one device job, notes only)
## Done (22:20 PST 12-15)
- Records: ErosMax v1t (6 fwd, tree a03c58046a92, start+last anchors, task 1735 RULE-voice span) did follow voice B (woman scene 0.45-0.52) and voice A (man scene 0.54-0.69). 1942's no-follow (one pass 8 fwd / split, tree c43101b15110, other prompt, "loud span" not whisper span) is not shown to be a layout effect.
- Speech check of the 12 existing 1942 clips (c31u02, measure1735 clips): every clip holds the same spoken line (whisper medium.en, 10 words); ECAPA whisper-span voice B 0.01-0.11 on v1/vs, plain -0.05..0.11: voice not followed; measure sees speech. Raw: c31u02 /mnt/raid/smarton/fasth3-t1735/work/e1942-1946.jsonl
- Job kit: data/t1946/job (drive1946.py arms v-start, v-text; run1946.sh; chain1946.sh; blx04-submit.sh). Copies here.
## Running
- Chain `t1946-chain` (detached, run 7770 folder: t1946-chain.log/.rc) waits for blx04 (live stream held it at 22:05 PST), then submits ONE job (label vsvt, arms v-start,v-text, seeds 42-44). Outputs data/t1946/out/vsvt/voice/{audio,clip,frames}-<arm>-s<seed>, rows.jsonl.
## Next
1. After the job: fasth3-box-hours add blx04 1946 <s> "v-start,v-text 6 clips"; copy audio-*.npy to c31u02 clips/e1946/wav/ and run measure1735.py clips (as for e1942, see /mnt/raid/smarton/fasth3-t1735/scripts); also 1942-style loud span, peak, clipping, noise floor.
2. Rows page section in /home/smarton/fasth3/private/erosmax-fast-voice-split/README.md; ROWS note; sulphur note.
3. If voice carried by v-start/v-text but lost with v-fl: read-only search on origin/ltx-rt tip (keys, mask, position, authors' code with file:line), PLAN note, follow-up 'Fix: reference voice lost with first + last pictures (ErosMax fast)'. Else layout not shown as cause.

## Update 22:40 PST (run 7775, urgent order msg 6470)
- Measure line (written before opening clips): "follows the voice" = ECAPA span sB >= 0.30 on the voice arm with the no-voice arm near 0.
- Done: 12-13 clips (task 1735, tree a03c58046a92, 6 fwd, voice first, woman scene) rescored with tonight's measure on c31u02 (work/measures-e1946r.jsonl): voice arm sB 0.52/0.50/0.45, anchor arm sB 0.12/0.03/0.15. They follow the voice.
- Read: 4x8 voice-encoder time-shard is not the cause (job script sets MINIMAX_H3_AUDIO_T_SHARD=0; 12-13 tree predates it). Packing/caps/rotary: no place found where voice rows are dropped (subagent read, cites in the PLAN note). Open: recipe (6 vs 8 fwd), voice position (first in 12-13, last tonight), tree.
- Running: ttp detach t1946-chain-a (run 7775): chain1946.sh chain-a "a:-:6f-af,6f-al,1p-al,1p-af:3" -> data/t1946/out/a/voice. Waits on blx04's users-first check (stream, 22:27 PST). Fallback c21u08 after 23:45 PST (staging ledger #10923; leaf not built there).
- Next: when chain-a ends, copy audio-*.npy to c31u02 clips/e1946a/wav, run measure1735.py, ROWS + sulphur notes; then run (b) on the 12-13 tree (build 7521c0d87053) 6 fwd voice first.

## 23:07 PST 12-15 (run 7778, after the 22:46 update, msg 6474)
- Owner's agent: no job to f201/f202/gbh01/gbh02 (they hold old 10Eros warm for a live stream). Run (a) goes at blx04's first free read, else c21u08 from 23:45 PST.
- Served tree 54bc1bd94258 (build a29b7b89691c) and 12-13 tree a03c58046a92 (build 7521c0d87053): builds exist on blx04; sources snapshotted to data/t1946/tree-<commit> (git archive). run1946.sh: label prefix s- = served tree, o- = 12-13 tree.
- Detached: t1946-chain-a (waits on blx04 users-first), t1946-chain-b (waits for chain-a.done, then s-served 1p-af,1p-al and o-1213 6f-af,1p-af), t1946-stage-build (rsync of build 91b739f8f40b to c21u08, ~4 of 6.9 G at 23:06), t1946-c21 (starter: 23:45 PST, leaf build + run (a) on c21u08 unless chain-a has started). Kit: tt-project/t1946/c21/ (commit 6f7150a00d8f).
- Served recipe note (serving note 748405a91d939e12): served ErosMax voice+first+last = h3-10eros-max-r2v twin, 8 forwards (9 points), Euler, one pass, list [voice, first, last]. Our 1p-af arm = that (steps 9, no low-res), but it also sets MINIMAX_H3_PROMPT_KEYFRAMES=1 (task 1942 form): say so in ROWS. No served box runs c43101b15110 or a03c58046a92.

## 23:40 PST 12-15 update (run 7787)
- Run (a) is on yyz2-c21u08: starter t1946-c21b (log data/t1946/c21/start.log, rc state/runs/7787/t1946-c21b.rc), chain1946c.sh: leaf build job (broker job 231, 23:38) then arms 6f-af, 6f-al, 1p-af, 1p-al (label c21a, seeds 42-44; box output t1946/out/c21a/voice).
- blx04's chain-a was stopped (it only waited for blx04); chain-a.done written by hand (0) so chain-b (s-served 1p-af/1p-al, o-1213 6f-af/1p-af) is released; it retries on blx04 while a stream holds it. start1946c.sh no longer counts chain-a.done as "started".
- Staging for c21u08: c21/stage-served-c21.sh (detached t1946-stage-served): tree-54bc1bd94258, tree-a03c58046a92, build-7521c0d87053 (cp -al of build-a29b7b89691c plus delta). c21/job1946d.sh (on the box at t1946/bin/job1946d.sh) = job1946c.sh with a label-prefix tree choice (s- served, o- 12-13).
- Next: when the leaf build and run (a) end, copy audio-*.npy to c31u02 and measure (measure1735.py + peak, clipping, noise floor, speech check); ROWS note, note to sulphur, rows page, PLAN note and follow-up. If blx04 is still held after run (a), send s-served and o-1213 on c21u08 with job1946d.sh (a chain1946c step per label), and stop chain-b first. Ledger 10923 now ends in 2 days. Keep the c21u08 staging.

## 00:00 PST 12-16 (run 7792)
- Run (a) read (c31u02 work/measures-e1946c.jsonl, extra-e1946c.jsonl): today's tree c43101b15110 FOLLOWS voice B with first+last pictures.
  sB 6 fwd: 0.517/0.502/0.451; 1 pass: 0.448/0.505/0.511; sA 0.03-0.09. af and al clips are byte-identical (pipeline orders references).
  ROWS and the first sulphur note (35c7665843f27437) are sent. Not yet: served tree 54bc1bd94258, 12-13 tree a03c58046a92.
- chain-b (blx04) stopped (blx04 held by a stream). Staging of both trees and the 6.9 GB build delta to c21u08 runs as detached t1946-stage2
  (the earlier t1946-stage-served waited on blx04 occupancy for a plain copy: stopped; the new one uses --step none).
  t1946-chain-d (run-served-c21.sh) waits for stage2, checks labels s-served/o-1213, then sends t1946d jobs (s-served 1p-af; o-1213 6f-af+1p-af).
  box bin/job1946c.sh is now job1946d.sh (old one: job1946c.sh.bak1946).
- Next: read c21 out/s-served/voice and out/o-1213/voice, copy to blx04 data/t1946/out/, run measure on c31u02 (scripts/run1946m.sh with the new label dir),
  PLAN note, follow-up "Fix: reference voice lost with first + last pictures (ErosMax)" if a cause is named, rows page in
  /home/smarton/fasth3/private/erosmax-fast-voice-split/README.md (blx04), box-hours add c21u08 1946, ledger 10923 --expires 2d, /mnt/raid c21u08 166 G free (under 200 G).

## 00:40 PST (run 7799)
- blx04 took the runs; c21u08 staging removed (214 G free, ledger 10923 closed).
- Job 972 (s-served 1p-af) failed at pytest start: ImportError `tt_py_test_utils_common` (the git-archive snapshot lacks it; each build dir holds it). Fix: run1946.sh PYTHONPATH now ends with `:$B`.
- Job 974 (o-1213 6f-af,1p-af) was queued before the fix; it reads the fixed script when it starts.
- chain-c (detached) resends s-served 1p-af after chain-b2 ends.
- Next: read both jobs' clips, copy audio-*.npy to c31u02, run scripts/run1946m.sh, post ROWS notes, sulphur note, rows page, box-hours, result.json.

## 00:45 PST 12-16 (run 7806)
- Sulphur scorer reply sent (note b5fb42fa4935b0b6; 'ROWS sulphur' line written). Disk of c21u08 done earlier (214 G free, ledger 10923 closed).
- Live: broker job 974 (o-1213 6f-af,1p-af) queued behind sulphur's job 973; chain-b2 waits on it; chain-c (served 1p-af resend, fixed PYTHONPATH) starts after chain-b2 ends (state/runs/7799/t1946-chain-b2.rc).
- Next: after each job read out/<label>/voice, copy audio-*.npy to c31u02 clips/e1946<x>/wav, scripts/run1946m.sh, ROWS + sulphur notes, rows page, box-hours, result.json.

## 00:52 PST 12-16 (run 7807)
- Job 974 (o-1213) failed in 68 s: driver read pme.WARMUP_SPLIT_VOICE_ENV, absent in the 12-13 tree. Fixed with getattr (commit 5a39a02258c8). Job 972 (served) failed earlier on import path (fixed).
- Live: chain-c (served 1p-af, resending; blx04 submit refused while another owner's jobs wait), then chain-e (o-1213 6f-af,1p-af; state/runs/7807/t1946-chain-e.rc, waits for data/t1946/chain-c.done). Disk of c21u08: 214 G (checked 00:51 PST); o960 received.
- Next: when each job ends read its rc/log at once (a failed start is never waited on), copy audio-*.npy to c31u02 clips/e1946<x>/wav, scripts/run1946m.sh, ROWS + sulphur notes, rows page, box-hours, result.json.

## 01:12 PST 12-16 (run 7814)
- Job 981 (served tree 54bc1bd94258, 1p-af): sB 0.448/0.505/0.511 (sA 0.03-0.09): FOLLOWS voice B. Job 984 (12-13 tree): 6f-af 0.518/0.502/0.451, 1p-af same as served. All three trees follow with first+last pictures; af/al byte-identical.
- ROWS notes (served, 12-13), sulphur note a98f378a1276050f, disk note (214 G), o960 receipt, box-hours (981, 984) done.
- Discrepancy with task #1942 (its one-pass v1 read 0.03/-0.04/0.07 on tree c43101b15110): 1942 used scene t1912/in (home.png as first AND last, prompt describes a sweet bubbly voice with a Japanese accent); mine used set-woman (distinct first/last, calm-voice prompt). Same keys/tree.
- Live: chain-f (detached t1946-chain-f, run dir 7814): jobs c-home (scene data/t1946/scenes/home = 1942's scene, 1p-af) and c-vd (woman pictures, prompt with the voice description), today's tree, seeds 42-44. run1946.sh picks the scene by label (c-home*, c-vd*).
- Next: when chain-f ends: copy out/c-home/voice and out/c-vd/voice audio-*.npy to c31u02 clips/e1946h, e1946v (sed run1946m.sh), read sB; then rows page (/home/smarton/fasth3/private/erosmax-fast-voice-split/README.md), PLAN note, follow-up if a cause is named, box-hours, result.json.

## 01:32 PST (run 7820)
- Answer: first+last pictures carry voice B on ErosMax fast (served, 12-13 and today's trees: sB 0.4-0.5, sA 0.03-0.09). Not (a). 1942's near-zero is its scene (same picture both ends, late flustered line). Rows page section written (blx04 private/erosmax-fast-voice-split/README.md). No tree fix; fix task is #1947.
- o973 staging on c21u08 (detached): t1946-stagefiles (tree rsync, ~197/264 MB at 01:31, weights hard link done, free 214 G), then t1946-stage-all (stage.sh, leaf build via broker ~270 s, check, `ROWS staged c21u08` note). Scripts: t1946/c21/stage-c21-files.sh, stage-c21-all.sh. Hand-over text: data/t1946/job/c21u08-staging.txt. Do not remove staging (coordinator queues removal).
- Next: when t1946-stage-all.rc exists, confirm ROWS staged note, df>=150 G, tell chat; promised usable ~01:50, latest 02:10 PST.
