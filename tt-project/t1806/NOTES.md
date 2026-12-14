# Task 1806 notes (voice-likeness measure to yyz2-c21u08)

State at 17:42 PST, 2026-12-13 (hand-off `waiting` of run 7118).

- Source (read only): yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735 (venv, dl-ecapa, dl-whisper, scripts, set; about 3 G).
  Nothing of ours runs there after 20:15 PST.
- Target: yyz2-c21u08:/mnt/raid/smarton/fasth3-t1735 (same path: the venv's scripts carry it). Ledger entry #10112
  (undo: rm -rf of that folder, expires in 3 days). The proof's work folder is inside it: proof-t1806.
- Route: `copy1806.sh pull` (c31u02 to /home/smarton/fasth3/data/t1806-relay on blx04), then `copy1806.sh push`
  (relay to c21u08). `ttp copy` caps rsync at 2 MB/s (measured 1.0-1.7 MB/s), so each leg takes 20-30 min.
- First reply to sulphur's note d29da41849af1b4f: 9662a98e6326a4d6 (17:30 PST, path promised by about 18:30 PST).
- sha256 list of the source, taken 17:36 PST: 20651 files, list hash 6114cccb21cc9078 (runs/7118/sums-c31.txt).
  - dl-ecapa/classifier.ckpt fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535
  - dl-ecapa/embedding_model.ckpt 0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2
  - dl-ecapa/mean_var_norm_emb.ckpt cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33
  - dl-whisper/model.bin 11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b
  - scripts/measure1735.py 7db3453c5280a084acde75ab702d767bafdb0e0b25836c1e24638a624a55d51d
- Proof clip: /home/smarton/fasth3/data/split-voice/snd/t1783-sv5/wav/ec-manfl-10-f2r2-2p-va-s42.npy,
  record sA 0.7694 (measures.jsonl of t1783-sv5; LIKENESS-sv5.md 0.769).

## What runs detached (all of run 7118; logs and .rc files in tt-project/state/runs/7118/)
1. `pull1806b`: the pull (dl-whisper/model.bin at 586 of 1474 MB at 17:41 PST, the venv after it).
2. `chain1806` (chain1806.sh): waits for the pull, checks the relay's sha256 against the source list, pushes to
   yyz2-c21u08 under `ttp lock --cpu`, checks the sha256 there, removes the relay, runs the measure on the proof clip.
   Its verdict lines start with SUMS, PUSH and PROOF; exit 0 only when the proof is within 0.005 of the record.
   (An early push of dl-ecapa, `push1806a`, already ended with rc 0.)
3. `reply1806` (reply1806.sh): waits for the chain; when it ended with 0, sends the path reply to d29da41849af1b4f
   (the path, the run line, the load line, the proof figure). Its log has the text and the note's id.

## Next steps (the wake)
1. Read runs/7118/chain1806.log and reply1806.log (`grep -E 'SUMS|PUSH|PROOF|took|rc=' ...`).
2. All ok: `ttp note "STAGED voice measure: yyz2-c21u08:/mnt/raid/smarton/fasth3-t1735 | proof <sA> against 0.7694 |
   SENT <note id of the reply>"`; check /home/smarton/fasth3/data/t1806-relay is gone; update these notes, tp-commit;
   hand off done with cells found, first-note, copy, proof, ledger, path-note; `no_push`.
3. reply1806 did not send (rc not 0) while the chain is ok: send the text its log printed with
   `ttp note --reply d29da41849af1b4f "<text>"`.
4. The chain failed: its exit says where (3 pull, 4 relay sha256, 5 push, 6 sha256 on c21u08, 7-8 proof set-up,
   9 proof figure off). A pull may be rerun only before 20:15 PST. A venv that does not run is fixed inside our
   folder on c21u08 only, with no package download onto the box. Rerun `chain1806.sh <new run dir>` after copying
   sums-c31.txt there and writing `0` to its pull1806b.rc once the relay is whole.

## Final state, 18:25 PST 2026-12-13 (run 7131): done
- Copy: sha256 of the relay and of yyz2-c21u08 equal the source list (20651 files each; chain1806.log 17:55 and 18:14 PST).
  Sizes on yyz2-c21u08 (MB): venv 1573, dl-ecapa 86, dl-whisper 1460, scripts 1, set 22. The relay on blx04 is removed.
- The chain's proof failed first (exit 8): the measure's ECAPA load reads its four checkpoints through the Hugging Face
  cache (dl-ecapa/hyperparams.yaml has pretrained_path speechbrain/spkrec-ecapa-voxceleb). On yyz2-c31u02 that is the
  login's ~/.cache/huggingface (snapshot 0f99f2d0ebe8…), which is outside the copied folder. Its four files have the
  same sha256 as dl-ecapa's own.
- Fix, in our folder only and with no download (`fix1806.sh`): /mnt/raid/smarton/fasth3-t1735/hf-home holds the same
  cache entry as links to dl-ecapa's files; the run line sets HF_HOME to it.
- Proof on yyz2-c21u08: ec-manfl-10-f2r2-2p-va-s42 sA 0.7694, record 0.7694 (diff 0.0000); 34 s with the model
  load, host load 36-40 of 64 (runs/7131/fix1806.log, measures-proof.jsonl).
- Path reply to the serving project's note d29da41849af1b4f: 42682abd72788e14 (18:22 PST). First reply: 9662a98e6326a4d6.
- Ledger entry #10112 on yyz2-c21u08 covers the folder (hf-home and proof-t1806 are inside it).
- Run line: cd $W && HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 $R/venv/bin/python -I
  $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $W <label dir> $W/measures.jsonl
  (R=/mnt/raid/smarton/fasth3-t1735; under `ttp lock --cpu yyz2-c21u08`).
