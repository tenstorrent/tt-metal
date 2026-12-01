# t1064: Chili's pipeline (what Chili runs between prompt and file)

no_push: measures, emulation, tables only. Nothing lands.

Deliverable folder: /home/smarton/fasth3/private/fine-noise/chili-pipeline/ (RULE.txt, CHILI.txt, index.html, sheets/, clips/)
Scratch: /home/smarton/fasth3/data/t1064/ (series/, enc/, maps/, look/, arms/, emu-*.jsonl, zoom-*.jsonl, pop-*.jsonl)
Run pattern: `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; timeout 280 tt-project/harness/bin/fasth3-cpu $PY -I tt-project/t1064/<script> ...`
Outside paths are read only: /home/smarton/chat-run (tools, Chili's clips and job records), /home/smarton/fasth3/data/t1062
(control frames), /home/smarton/fasth3/data/t1030/card. Nothing of this task is written there (checked 17:30 PST).

## State at 18:05 PST 2026-11-30 (run 3869): finished

All three cells answered; no device arm (0 blx04 jobs). CHILI.txt and index.html are in the deliverable folder.
- Step 1 (chili-rhythm): verdict C by RULE.txt. parts/step1.txt, parts/pop.txt. `result:` note 17:18 PST.
- Step 2 (emulate): 12 arms x 2 seeds scored (data/t1064/emu-tools.jsonl 22 rows, zoom-tools.jsonl 4 rows, rhythm
  rows beside them). soft, blend3, rt-blend, rt-mi: absent by RULE.txt (soft by less detail, the others by mixing
  frames; blend3 and rt-blend ghost moving edges on the stills); zoom115, zoom130, soft-grain, blend3-grain,
  rt-blend-grain: weaker; ctl-grain, rt-mi-grain: same. Reading: parts/step2.txt. Each arm has its `result:` note
  (fin1064.sh sent the ABSENT ones, notes1064.sh the others; data/t1064/absent-noted.txt, arm-noted.txt).
- Step 3 (chili-items): parts/step3.txt. Chili is Prodia's hosted service (sulphur's reply 50fea19c3d678d12 to our
  note f42a6eba3dc1d34b, 17:50 PST): what no file here shows is marked "not readable: hosted service".
  `result:` note 17:55 PST.
- Step 4: no device arm, reasons in parts/notrun.txt; the next arm in parts/next.txt.
- CHILI.txt is assembled by `python -I tt-project/t1064/report1064.py chili` from parts/answer.txt, step1.txt,
  pop.txt, step2.txt, step3.txt, notrun.txt, next.txt and the two printed tables; `... page` writes index.html.
  Change a part, then rerun both.

The answer in short: between model and file Chili runs nothing we do not (no added frames, no resize, no grain, one
x264 crf 17 encode that is not the cause). The difference is in the frames its model makes (another picture at the
same seed, less fine detail in the fur, not steadier detail). Our fur reaches Chili's flicker only by losing detail
or mixing frames. What Chili's server runs before the VAE is not readable.

Outside paths touched, all read only: /home/smarton/chat-run (tools, ref/ clips, ref/chili-jobs),
/home/smarton/fasth3/data/t1062 (frames, exports), /home/smarton/fasth3/data/t1030/card,
/home/smarton/fasth3/private/fine-noise/recipe-audit, tt-project/t1062, t1048, t1049/NOTES.md, t990/bgstab.py,
models/tt_dit (grep), task records through `ttp task`. Writes only in the deliverable folder, data/t1064,
tt-project/t1064, the run folder and one `mktemp -d` folder (removed). Ledger: #6777 (data), #6778 (deliverable).
