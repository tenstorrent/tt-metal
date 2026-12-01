# t1064: Chili's pipeline (what Chili runs between prompt and file)

no_push: measures, emulation, tables only. Nothing lands.

Deliverable folder: /home/smarton/fasth3/private/fine-noise/chili-pipeline/ (RULE.txt, CHILI.txt, index.html, sheets/, clips/)
Scratch: /home/smarton/fasth3/data/t1064/ (series/, enc/, maps/, look/, arms/, emu-*.jsonl, zoom-*.jsonl, pop-*.jsonl)
Run pattern: `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; timeout 280 tt-project/harness/bin/fasth3-cpu $PY -I tt-project/t1064/<script> ...`
Outside paths are read only: /home/smarton/chat-run (tools, Chili's clips and job records), /home/smarton/fasth3/data/t1062
(control frames), /home/smarton/fasth3/data/t1030/card. Nothing of this task is written there (checked 17:30 PST).

## State at 17:46 PST 2026-11-30 (run 3869)

Step 1 (chili-rhythm): done. Verdict C by RULE.txt: Chili adds no frames, the encoder is not the cause, no resize or
grain after the VAE. Text: parts/step1.txt. `result:` note 17:18 PST.

Step 2 (emulate): clips built (data/t1064/arms/: ctl, soft 0.58 px, blend3, rt-blend, rt-mi, each with -grain;
zoom115, zoom130), scoring detached:
- `emu1064` (emu1064.sh): tool rows -> data/t1064/emu-tools.jsonl (22 rows when done), rhythm -> emu-rhythm.jsonl,
  PSNR -> emu-psnr.txt. Ends with EMU-DONE in tt-project/state/runs/3869/emu1064.log.
- `zoom1064` (zoom1064.sh): zoom-tools.jsonl, zoom-rhythm.jsonl (4 clips), after emu1064 ends. ZOOM-DONE.
- `page1064` (page1064.sh): playable /v1 copies in the deliverable's clips/, sheets fur-s42/43.png, edge-s42/43.png,
  background rows data/t1064/bg-rows.jsonl (soft, blend3 against the control). PAGE-DONE.
- `fin1064` (fin1064.sh): sends 'result: ABSENT <arm>' once per arm as rows arrive (data/t1064/absent-noted.txt),
  then, after the three above, copies the zoom clips, writes data/t1064/table-emu.txt, table-pop.txt and index.html.
  FIN-DONE; rc tt-project/state/runs/3869/fin1064.rc.
- So far: soft ABSENT (1.79 / 3.39, 1.61 / 2.95: less detail, F and A fall together); blend3 ABSENT by F
  (1.20 / 4.61, 1.10 / 4.15; ghost check on the edge sheets still to do); grain makes every number worse.

Step 3 (chili-items): text in parts/step3.txt. Note to sulphur f42a6eba3dc1d34b (17:27 PST, delivered, no answer).
Step 4: no device arm (parts/notrun.txt). 0 blx04 jobs.

## Next step (after fin1064 ends: `ttp detach --check tt-project/state/runs/3869/fin1064.rc`)

1. Read data/t1064/table-emu.txt (step 2 table, classes, background rows) and the logs' last lines (emu1064, zoom1064,
   page1064, fin1064 in tt-project/state/runs/3869/). Look at sheets/edge-s42.png, edge-s43.png (ghosting of blend3,
   rt-blend, rt-mi) and fur-s42/43.png: an AI look on stills, said so.
2. Write parts/answer.txt (the answer, first), parts/step2.txt (reading of the step 2 table: per arm absent / weaker /
   same, "less detail" or not, ghosts, the 1.5 times slower motion of the re-timed arms, background line) and
   parts/next.txt (the next arm). Then `python -I tt-project/t1064/report1064.py chili` writes CHILI.txt and
   `... page` rewrites index.html. Check both.
3. tp-commit; `ttp note` the result; `ttp obligation receipt o349 "<evidence>"`; result.json (done, no_push, cells
   chili-rhythm, emulate, chili-items, `message` for the chat). Ledger entries are in: #6777 (data), #6778 (deliverable).

Points for the answer (check each against the final table before writing it):
- Between model and file Chili runs nothing we do not: no interpolation, no repeated or blended frames, no resize,
  no grain; x264 crf 17 (our frames through the same settings keep their numbers). One full-size pass, 8 calls,
  243 frames at 24.
- Chili's fur has less 1-3 px detail (A 3.27 / 3.02 against 5.82 / 5.25), not steadier detail: its flicker per unit
  of detail is higher than ours (F/A 0.65 / 0.66 against 0.565 / 0.57). Whole-frame F is already equal (1.90 / 2.04
  against 2.05 / 2.06).
- soft (0.58 px blur): ABSENT, less detail. blend3: ABSENT by F with A x0.79; mark ghosts if the edge sheet shows them.
  Grain: worse. rt-blend, rt-mi, zoom115, zoom130: read the table.
- Mystic dense is already measured (task 1048, job 711: 3.02 / 4.88): not Chili's fur.
- H3 VAE: temporal ratio 4, decode clips of 17 frames, so the 3-frame rhythm is not the VAE's pitch
  (models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py:60). The model has no frame-rate input for text to video.
- Open: Chili's model file, start noise, sampler, sigma list, text encoder, attention (its serving code or config).
- Outside paths touched, all read only: /home/smarton/chat-run (tools, ref/ clips, ref/chili-jobs),
  /home/smarton/fasth3/data/t1062 (frames, exports), /home/smarton/fasth3/data/t1030/card,
  /home/smarton/fasth3/private/fine-noise/recipe-audit, tt-project/t1062, t1048, t990/bgstab.py,
  models/tt_dit (grep). Writes only in the deliverable folder, data/t1064, tt-project/t1064 and the run folder.
