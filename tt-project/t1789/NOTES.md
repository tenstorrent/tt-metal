# t1789 notes (sheet + first + last with a character in neither picture)

Run dir of run 1: tt-project/state/runs/7073. No push (measurement, tables, notes only).

## Done (14:48 PST 12-13)
- Step 1: fix line in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md (the paragraph after the Answer table);
  copy /tmp/t1789-fixline.txt; noted as `TABLE lightx2v fix line`. Answer: none is known.
- Step 2: blind spot yes for all three models (the same ex4 sheet, first and last files in task 1786 (ErosMax),
  /home/smarton/fasth3/data/t1543/lxr-rfl (LightX2V) and /home/smarton/fasth3/data/t1524/hfr-rfl (HyperFlow);
  both sheet characters are in both pictures). Noted as `BLIND SPOT`. So three device jobs.

## Decided
- Novel character: the ginger cat with a cream chest of our own clip
  /home/smarton/fasth3/data/flash-still/out/t1762fl-served/t1762fl-served-st3s-n243-f6-t-s42.mp4 (task 1762);
  every 30th frame at /tmp/t1789cat/f01..f09.jpg; the cat is about 100 x 90 px near x 585-700, y 595-690.
- Why it can tell: task 1786's video cell twin, told only "A cat", drew brown / grey / grey-brown tabbies.
  The prompt names "the cat" with no colour; the same text for the cell and its twin.
- Sheet in ex4's form: 1344x768, black bars x 0..143 and 1215..1343, rows y 0..285, 289..485, 489..767,
  mid-row panels split at x 389, 567, 969; panel background grey 210.
- refs = [sheet, first (anchor first), last (anchor last)] -> the sheet is <Picture 1> in the cell.
- Same noise: the tip draws condition noise first (2 blocks twin, 3 blocks cell), so the same seed is not the same
  noise. Hook draw_request_latents in the drivers: in ref mode draw the twin's stream (first, last blocks, video,
  audio) from manual_seed(seed) and the sheet's block from manual_seed(seed + 3000003); record sha256 of the video
  and audio noise in both modes.
- Drivers: ErosMax from tt-project/t1786 (drive1786.py, job1786.sh, send1786.sh, read1786.py); LightX2V and
  HyperFlow from tt-project/t1785 (drive1785.py: new arm, hook at line 637; job1785.sh).

## Next step
Build the sheet and the prompt (inputs under /home/smarton/fasth3/data/ref-cells-erosmax/in-novel), then
RULE-sheet-novel.txt beside /home/smarton/fasth3/data/ref-cells-erosmax/RULE.txt (sha256 noted) before any clip,
then the drivers, then the ErosMax job under `ttp lock yyz2-d30u08`.

## 14:55 PST: sheet, prompt and rule done (4th compaction)
- Sheet built: /home/smarton/fasth3/data/ref-cells-erosmax/in-novel/sheet.png by tt-project/t1789/sheet1789.py
  (cat frames /tmp/t1789cat/f01..f09.jpg = every 30th frame of task 1762's clip
  /home/smarton/fasth3/data/flash-still/out/t1762fl-served/t1762fl-served-st3s-n243-f6-t-s42.mp4; /tmp/t1789-garden0.png =
  frame 0 of /home/smarton/fasth3/data/t1524/hfr-rfl/frames.yuv). Character: a ginger tabby cat with white paws.
- in-novel/ holds sheet.png, first.png, last.png (task 1786's), prompt.txt (one text for cell and twin).
- Rule written before any clip: tt-project/t1789/RULE-sheet-novel.txt = /home/smarton/fasth3/data/ref-cells-erosmax/RULE-sheet-novel.txt,
  sha256 8f296ba3b20e6f7ac40893872e66b7e0d08186df0d081260e25ea8ae385cfd61.
- Next: (1) note the sheet and rule sha; (2) check the order of prepared visual refs (sheet first?) in origin/ltx-rt
  references.py for the same-noise hook; (3) drive1789.py (from t1786/drive1786.py: cell `novel`, prompt.txt, hook on
  pm.draw_request_latents, noise sha256 per row), job1789.sh, send1789.sh, read script; (4) ErosMax job detached under
  `ttp lock yyz2-d30u08`; (5) patched t1785 driver (arm `sht`) for LightX2V and HyperFlow; (6) reads, tables, ROWS/PATHS notes.

## 15:01 PST: state at the 5th compaction
- Reference order confirmed (origin/ltx-rt references.py line 191: non-anchored first, anchored last): in the cell the
  condition shapes are (sheet, first[, last]); the hook takes `shapes[:-n]` as the sheet, `shapes[-n:]` as the anchors.
- Decision: ONE driver for all models, tt-project/t1789/drive1789.py (from t1786/drive1786.py), not a patched t1785 driver.
  Env T1789_MODEL em|lx|hf, T1789_ARM fl (start + last) | st (start only), T1789_MODE ref|fl. Tags em-fl, lx-fl, hf-fl, lx-st.
  Create kwargs: em none (file by env H3_TRANSFORMER_FILE, layout comfy_pruned); lx `lora_path` = ref2v v1.0 (cell) or
  fl2v v1.3 (twin), `lora_strength=1.0, dit_fsdp=False`; hf `lora_path` = hyperflow 8step v1.0, `video_shift=12.0,
  audio_shift=3.0, dit_fsdp=(MODE == "ref")`, eager audio decode, env MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 (+
  MINIMAX_H3_DIT_FSDP=1 in mode ref). Adapters on the box: $T/models/lightx2v-h3-turbo. Base job env: t1785/job1785.sh 36-60.
- Same-noise hook: replace `pm.draw_request_latents`; in the cell draw the twin's stream (anchors only) off the request's
  generator, the sheet's block from a second generator seed + 3000003, concat (sheet, anchors); sha256 of video, audio and
  anchor noise in each row; the read asserts cell = twin.
- Update 7074.14 (owner's agent, message 5470): 4th job `lx-st` = LightX2V + the sheet + start picture only, beside its
  start-only twin, seeds 42-44, raw luma at 8 / 24 / 120, held or not. Records: task 1524 has it on ONE seed (arms lxr-rf,
  lx-f; t1524/NOTES.md 112-133), another tree, the ex4 sheet: not enough, the job runs. Rule gets a dated block first.
  Note at the end: `ROWS lightx2v refs start-only: ...` and a line in CELLS-base.md.
- Order o879 (user msg 5477): the LightX2V rows and table line name the transformer and adapter of each arm (cell:
  transformer_ref + ref2v adapter v1.0, pictures as anchored references; twin: transformer + fl2v adapter v1.3).
- Obligation o877 (due 19:30 PST): `ttp obligation progress o877 "<evidence>"`, at the end `ttp obligation receipt o877 "<evidence>"`.
- Next: ack the two updates; append the start-only block to the rule (sha noted); write drive1789.py, job1789.sh,
  send1789.sh, read1789.py/.sh, rows1789.py; commit; `ttp occupancy yyz2-d30u08 --step test`; launch
  `ttp detach chain1789 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1789/send1789.sh chain em-fl lx-fl hf-fl lx-st`.

## 15:06 PST: state at the 6th compaction
- Rule: both blocks written before any clip; sha256 7a0ce7c5369b048b5bd71d434f6ba9a67b71ad52f53c271a9fce8dfe93f240cf
  (noted). The two updates (7074.14, o879) are acked.
- Written: drive1789.py (one driver, tags em-fl, lx-fl, hf-fl, lx-st; modes ref / fl; the same-noise hook on
  `pm.draw_request_latents`; warm clip seed 41 not kept) and job1789.sh (box side, `<tag> <budget>`; folder
  /mnt/raid/smarton/fasth3-d30u08/t1789; per-model env as job1786.sh / job1785.sh).
- No clip of any arm exists yet. No device job sent yet.
- Local results: ErosMax → /home/smarton/fasth3/data/ref-cells-erosmax/out/novel-em-fl; base models →
  /home/smarton/fasth3/data/ref-cells-base/out/novel-<tag>; job logs under each folder's jobs/.
- Next: send1789.sh (from t1786/send1786.sh; chain em-fl lx-fl hf-fl lx-st), ledger entry for the box folder t1789,
  commit, `ttp occupancy yyz2-d30u08 --step test`, launch
  `ttp detach chain1789 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1789/send1789.sh chain em-fl lx-fl hf-fl lx-st`,
  `ttp obligation progress o877 ...`; while it runs: read1789.py / read1789.sh / rows1789.py (from t1786's).

## 15:10 PST: state at the 7th compaction
- Done since 15:06: send1789.sh + selftest1789.py/.sh written and committed (9d6c85bbdae5); the CPU self-test of the
  noise hook passed on the box for arms fl and st; ledger entry #10042 (folder t1789 on the box); inputs copied to
  /home/smarton/fasth3/data/ref-cells-base/in-novel/ too.
- Chain launched 15:07 PST: `ttp detach chain1789` (pid 2770145), tags em-fl, lx-fl, hf-fl, lx-st in that order.
  Log: tt-project/state/runs/7073/chain1789.log; rc: tt-project/state/runs/7073/chain1789.rc.
  retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7073/chain1789.rc
  Job t1789-em-fl-1 started on the box at 15:07:39 PST.
- o877 progress sent 15:08 PST.
- Not written yet: read1789.py, read1789.sh, rows1789.py (base: tt-project/t1786/read1786.py, read1786.sh).
- Next: write the read scripts while the chain runs; per finished tag: run the read under
  `ttp lock --cpu yyz2-d30u08`, pull out/<tag>/read/, LOOK at the grids (the look decides), send the ROWS note,
  add the dated sections to CELLS-erosmax.md / CELLS-base.md, copy pairs and strips to private/fl2v-ref/cells-*/.
- If the chain log shows `T1789 FAILED` in mode ref with an assert of the hook: fix drive1789.py `_draw`, remove
  out/<tag>/ref/failed on the box, send that tag again.

## 15:17 PST: state at the 8th compaction (hand off `waiting` after the re-send)
- ErosMax (em-fl): job done, both modes, seeds 42-44 (15:11 PST). Not read yet.
- lx-fl and hf-fl failed within 30 s each at create_pipeline (`MiniMaxH3Pipeline.__init__() got an unexpected keyword
  argument 'lora_path'`): my driver used the plain pipeline class; the step adapters load only through
  `MiniMaxH3TurboPipeline`. Fixed in drive1789.py (commit 85b4f7642130). The fix reached the box before the lx-st
  submit: lx-st mode ref ran clean with it (pipeline MiniMaxH3TurboPipeline, ref2v adapter v1.0, 4 forwards, 3 seeds).
- `failed` / error.txt of lx-fl and hf-fl removed on the box and locally (15:15 PST); re-send as chain `chain1789b`
  (`send1789.sh chain lx-fl hf-fl lx-st`; a tag with both `done` files is skipped).
- Reader: `ttp lock --cpu yyz2-d30u08 -- bash tt-project/t1789/read1789.sh <tag>` (detached; writes
  <data dir>/out/novel-<tag>/read/: rows.md, noise.json, look-<mode>-s<seed>.jpg, crops.jpg, pair-s<seed>.mp4).
- Left: the reads of the four tags, the look (it decides), the ROWS notes (erosmax, lightx2v, hyperflow, start-only),
  the dated sections in CELLS-erosmax.md and CELLS-base.md (o879: name transformer and adapter of each LightX2V arm;
  the serving project refuses LightX2V + picture refs + start/last today), pairs and strips under
  /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/ and cells-base/, the PATHS note, o877 receipt, result.json.
- Not taken up here: the Flash job of update 7083.10 / order o882 (task 1793's).

## 15:19 PST: hand-off `waiting` on chain1789b (lx-fl, hf-fl sent again at 15:17 PST)
- lx-st (LightX2V + sheet + start only): job done, both modes, seeds 42-44 (15:16 PST); its read `read1789-st` started
  detached at 15:17 PST (log: tt-project/state/runs/7073/read1789-st.log; files: /home/smarton/fasth3/data/ref-cells-base/out/novel-lx-st/read/).
- em-fl read done at 15:17 PST (files: /home/smarton/fasth3/data/ref-cells-erosmax/out/novel-em-fl/read/). Same noise
  in cell and twin on all three seeds (video, audio, anchors true; hooked true). First pass only, the look is NOT done:
  | seed | cell luma 0/8/24/120 | twin luma 0/8/24/120 | cell last | twin last | flicker cell | twin | fur figure cell | twin |
  | 42 | -7.6 / -7.1 / -8.0 / -8.4 | -7.4 / -7.0 / -8.2 / -9.2 | -6.4 | -6.3 | 1.78 | 1.74 | 0.235 | 0.315 |
  | 43 | -7.7 / -7.5 / -8.9 / -7.9 | -7.4 / -6.6 / -7.3 / -6.6 | -6.7 | -6.5 | 1.60 | 2.06 | 0.181 | 0.402 |
  | 44 | -7.5 / -7.2 / -8.8 / -8.5 | -7.3 / -3.2 / +1.2 / -0.9 | -6.5 | -6.4 | 1.70 | 2.10 | 0.290 | 0.465 |
  Cell's best fur window: gain 0.99 at frame 180 on all three seeds (x 1008-1072, y 400-480, 160x120); twin's: gain
  0.43 / 0.53 / 0.82 (frames 120 / 180 / 60). The fur figure is higher in the twin than in the cell, so the first pass
  does not tell them apart: look at look-ref-s<seed>.jpg against look-fl-s<seed>.jpg and at crops.jpg.
- Next run, in order: (1) `tail -3` of chain1789b.log (both tags rc 0?) and read1789-st.log; (2) detached reads of
  lx-fl and hf-fl; (3) the look per tag (a subagent per tag: six frames per clip beside in-novel/sheet.png, by the
  rule in RULE-sheet-novel.txt), crops.jpg seen by me; (4) the four ROWS notes; (5) the dated sections in
  CELLS-erosmax.md and CELLS-base.md and the files under /home/smarton/fasth3/private/fl2v-ref/cells-erosmax/ and
  cells-base/; (6) the PATHS note, `ttp obligation receipt o877`, result.json with `message`, `cells`, `no_push`.
