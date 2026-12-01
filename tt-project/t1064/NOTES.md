# t1064: Chili's pipeline (what Chili runs between prompt and file)

no_push: measures, emulation, tables only. Nothing lands.

Deliverable folder: /home/smarton/fasth3/private/fine-noise/chili-pipeline/ (RULE.txt, CHILI.txt, index.html, sheets/, clips/)
Scratch: /home/smarton/fasth3/data/t1064/ (series/, enc/, maps/, look/, arms/, emu-*.jsonl, zoom-*.jsonl, pop-*.jsonl)
Run pattern: `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; timeout 280 tt-project/harness/bin/fasth3-cpu $PY -I tt-project/t1064/<script> ...`
Outside paths are read only: /home/smarton/chat-run (tools, Chili's clips and job records), /home/smarton/fasth3/data/t1062
(control frames), /home/smarton/fasth3/data/t1030/card. Nothing of this task is written there (checked 17:30 PST).

## State at 17:55 PST 2026-11-30 (run 3869)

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

## Next step (after fin1064 ends)

1. Read data/t1064/table-emu.txt and table-pop.txt; look at sheets/edge-s42.png, edge-s43.png (ghosting of blend3,
   rt-blend, rt-mi) and fur-s42/43.png: an AI look on stills, said so.
2. Write CHILI.txt in the deliverable folder: the answer, then parts/step1.txt, the population table, the step 2
   table with its reading, parts/step3.txt, parts/notrun.txt, the next arm. Check index.html plays each clip.
3. tp-commit the t1064 files; ledger entries for the two folders; `ttp obligation receipt o349`; result.json.
