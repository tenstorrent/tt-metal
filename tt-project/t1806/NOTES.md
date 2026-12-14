# Task 1806 notes (voice-likeness measure to yyz2-c21u08)

State at 17:37 PST, 2026-12-13.

- Source (read only): yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735 (venv, dl-ecapa, dl-whisper, scripts, set; about 3 G).
  Nothing of ours runs there after 20:15 PST.
- Target: yyz2-c21u08:/mnt/raid/smarton/fasth3-t1735 (same path: the venv's scripts carry it).
- Route: `copy1806.sh pull` (c31u02 to /home/smarton/fasth3/data/t1806-relay on blx04), then `copy1806.sh push`
  (relay to c21u08). `ttp copy` caps rsync at 2 MB/s, so each leg takes about 20-30 min; `-z` is on.
- First reply to sulphur's note d29da41849af1b4f: 9662a98e6326a4d6 (17:30 PST, path promised by about 18:30 PST).
- sha256 list of the source, taken 17:36 PST: 20651 files, list hash 6114cccb21cc9078 (run folder 7118, sums-c31.txt).
  - dl-ecapa/classifier.ckpt fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535
  - dl-ecapa/embedding_model.ckpt 0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2
  - dl-ecapa/mean_var_norm_emb.ckpt cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33
  - dl-whisper/model.bin 11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b
  - scripts/measure1735.py 7db3453c5280a084acde75ab702d767bafdb0e0b25836c1e24638a624a55d51d
- Proof clip: /home/smarton/fasth3/data/split-voice/snd/t1783-sv5/wav/ec-manfl-10-f2r2-2p-va-s42.npy,
  record sA 0.7694 (measures.jsonl of t1783-sv5; LIKENESS-sv5.md 0.769).

## Next steps
1. Pull done (`ttp detach --check tt-project/state/runs/<run>/pull1806b.rc`; if the run folder changed, rerun
   `ttp lock --shared yyz2-c31u02 -- bash tt-project/t1806/copy1806.sh pull`, rsync resumes) and only before 20:15 PST.
2. `ttp lock --cpu yyz2-c21u08 -- bash tt-project/t1806/copy1806.sh push` (detached).
3. `copy1806.sh sums c21` against the list above (all files, or at least the five named).
4. Proof on c21u08 in /mnt/raid/smarton/fasth3-t1806 (work folder), under `ttp lock --cpu yyz2-c21u08`:
   `cd <work> && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py
   clips $R/set $R/dl-ecapa $R/dl-whisper <work> <label dir with wav/*.npy> <out.jsonl>`; sA within 0.005 of 0.7694.
5. Ledger entry on yyz2-c21u08 (undo: rm -rf of the two folders, expires 3d), second reply to d29da41849af1b4f,
   `STAGED voice measure: ...` note, remove the relay folder, hand-off.
