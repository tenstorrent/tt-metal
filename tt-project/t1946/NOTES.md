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
