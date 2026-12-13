# t1730: yyz2-d26u08 as a FastH3 dev device box again (after Quad's release of 12-12)

Times are PST (America/Los_Angeles). Run 6785 started 20:31 PST 2026-12-12.

## State found (20:38 PST)
- The lane folder of task 1594 is still on the box: `/home/smarton/fasth3-d26u08` (tree ba296b215de6 built there,
  build key f1d42f712847; venv; weights 164 G: base H3, Flash fl2va_bf16, LightX2V fl2v turbo, HyperFlow 8-step;
  kernel cache `cache/jit` 3.5 G kept). Only the DiT cache (`cache/dit`, about 90 G) was removed and no READY file.
  The spec expected an empty box: nothing had to be copied for the proof.
- Read only: ssh works; `ttp occupancy yyz2-d26u08 --step test` free; lock probe free;
  `bin/job1594.sh chips`: 32 of 32 (PCI 32, device nodes 32, firmware answers on 32; link c6:00.0 at 16.0 GT/s,
  Quad's cap, the other 31 at 32.0); heartbeat advances on all 32; fw 19.17.1.0; temps 36-44 C.
  Disk: root 365 G free, /mnt/raid 767 G free.
- Machine change #9775 (yyz2-d26u08: FastH3 folder in use again; undo `ssh yyz2-d26u08 rm -rf /home/smarton/fasth3-d26u08`).
- Note to Quad: 3f64de01fcc44ac1 (reply to deac9656ee479c03).

## Chain (started 20:38 PST, detached as `d26lane`)
- `tt-project/t1730/lane1730.sh all`: DiT cache build jobs (label flashon-d26c, tasks/build.env, each at most 570 s,
  under `ttp lock yyz2-d26u08`), then one proof job (label flashon-d26p, 300 s) and the byte rows in
  `/home/smarton/fasth3/data/t1730/PROOF.txt` (last line `BYTES_EQUAL ...` or `BYTES_DIFFER ...`).
- Log `tt-project/state/runs/6785/d26lane.log`, rc `tt-project/state/runs/6785/d26lane.rc`; job logs
  `/home/smarton/fasth3/data/t1730/chain/<tag>.log`.
- Wait check: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6785/d26lane.rc`
- If a later run finds the chain gone without PROOF.txt: start `lane1730.sh all` again (it resumes: finished cache
  leaves stay, `out/flashon-d26c/done` skips the build stage; for a second proof set T1730_PROOF_LABEL to a new label).

## Twin
blx04 job 343 (tree 14036f3c9c2f), `/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json`:
frames_sha256 0b9816e08261..., audio_sha256 b0a8bb3af139..., latent_sha256 9e4ba95f7a2ecf18. Same bytes on blx04 job 366
with tree ba296b215de6 (the box's tree) and on yyz2-d30u08, yyz2-c21u08.

## Next step
1. Chain ended: read PROOF.txt. BYTES_EQUAL: READY on the box, comment lines in `harness/bin/fasth3-lanes.txt`,
   `tt-project/t1730/USABLE`, `fasth3-box-hours add yyz2-d26u08 1730 <s> <what>`, `ROWS yyz2-d26u08 usable ...` note,
   note to Quad. BYTES_DIFFER or a failed job: 'not usable', note to Quad with the evidence, no reset.
2. Weights still missing against the spec's list (LightX2V ref2v turbo, transformer_ref, ErosMax v1t, Mystic,
   the ErosMax upscaler) and a build for current tips (key 7521c0d87053): see the lines below once done.

## 20:46 PST: state after the 3rd compaction

- Commit of new files: `tp-commit` of `lane1730.sh` and `NOTES.md` was refused ("git add refused: a run without its own
  worktree never changes branches or commits in the project root"): the root git guard (template 0.2.2195) refuses the
  `git add` tp-commit needs for a new file. Not worked around. The files stay on disk here. Upstream note
  eebe7be430bfc39a (to tt-project). Goes in the hand-off as an `upstream:` follow-up.
- Chain `d26lane` runs (first cache build job c1-043817 since 20:38:22 PST). Expected: 2 build jobs, then the proof.
- Notes sent: Quad 3f64de01fcc44ac1 (start). Machine change #9775.

### Weights still to add after the proof (step 5), with their sources

No key exists for box-to-box ssh (d30u08 -> d26u08), none is made. So: big files by public fetch on the box, no token;
small files by rsync from blx04 (about 3.8 MB/s).
- ErosMax v1t: https://huggingface.co/TenStrip/10Eros-Max/resolve/main/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors,
  40222982712 bytes, sha256 204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b, to models/v1/v1t.safetensors
  (recipe: tt-project/t1452/setup1452e.sh eros()).
- Mystic: URL and sha256 at tt-project/t1437/bffetch1437.sh:83, to models/mystic-h3 (tt-project/t1714/stage1714.sh).
- LightX2V reference path: models/minimax-h3/transformer_ref (14 shards, about 62 G, public fetch as box1588.sh fetch
  transformer did; sha list /home/smarton/models/minimax-h3/SHA256SUMS) and
  models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (1383677808 bytes, from blx04).
- ErosMax upscaler: models/erosmax/upscaler.safetensors (364309088 bytes; public recipe in setup1452e.sh, UPS_URL).
- Flash reference adapter: /home/smarton/fasth3/data/flash/ref2va_bf16 on blx04.
A CPU or disk step on the box runs before READY is written, or under `ttp lock yyz2-d26u08 -- ssh ...` in batches.

### Later trees (step 4)

The lane runs trees of build key f1d42f712847 only (in-place tree ba296b215de6, or `T1594_TREE=tree-<12 hex>`).
Tip a03c58046a92 has key 7521c0d87053 (built on blx04 at /home/smarton/fasth3/data/builds/7521c0d87053). job1594.sh has
no per-tree build choice yet (job1588.sh has: a BUILD file in the tree, build-<key>, DONE-check-<key>;
tt-project/t1588/stage1588.sh build|tree, tipstage1588.sh). Task 1594 built on the box; a copied build was never tried
there (same OS: Ubuntu 22.04.5, glibc 2.35).

### Next step

When `d26lane.rc` exists: read `d26lane.log` and /home/smarton/fasth3/data/t1730/PROOF.txt. BYTES_EQUAL: READY on the box,
comment lines in tt-project/harness/bin/fasth3-lanes.txt (commit in the harness repo), tt-project/t1730/USABLE,
fasth3-box-hours, the `ROWS yyz2-d26u08 usable` note, a note to Quad (reply to deac9656ee479c03). Else: 'not usable',
the rows, a note to Quad with the evidence, no reset.

## 20:56 PST 12-12: state after the 4th compaction: the proof DIFFERS, the box is NOT usable

- Coordinator update of 20:45 PST (message id 5096, the box rules): no outside package, binary or download run on the
  box; no credential; everything of ours only under /home/smarton/fasth3-d26u08, nothing under /mnt/raid; no change to
  TDP, clock, PCIe caps, Vmin or bricks; nothing done to the telemetry pod; no encode on the box. Acked. This task
  installed and downloaded nothing on the box; nothing of ours is under /mnt/raid (checked). The earlier text here
  about a public fetch of weights on the box is void: no weights were brought in this run.
- How the env got onto the box: task 1594 (12-09) made the venv there with `uv venv` + `uv pip install` (PyPI and the
  PyTorch CPU index), built the tree there, fetched base H3 and Flash from public Hugging Face there with no token and
  rsynced the two adapters from blx04. So it was not "a built copy" (context gap for the hand-off).
- Chain d26lane (rc 0): cache jobs c1-043817 (503 s, stopped on time as planned) and c2-044643 (118 s), CACHE_OK
  20:48:46 PST; proof job p1-044850 20:48:55-20:50:41 PST, 109 s, rc 0, device opened, call_s 15.138 at load 15.3.
  Device seconds: 730.
- Result (/home/smarton/fasth3/data/t1730/PROOF.txt): BYTES_DIFFER. Noise equal to the twin; latent 313793173aa3,
  frames 0ff16f8e516d, audio b8b0d9c66245 against the twin's 9e4ba95f7a2e, 0b9816e08261, b0a8bb3af139. The four
  renders of this request (c2 and p1, warm-up and row clip each) have four frame hashes (72ba0b0de13f, dd46b408aba2,
  db66df1a3f25, 0ff16f8e516d): the box is still not repeatable, as in task 1594 on 12-09 (there the diagnostic found
  equal inputs and self-test, first difference after forward 1 on 32 of 32 chips, no chip named).
- No more device jobs from this task (exception 3833: no other device job, no study). No READY, no USABLE.
- Left to do: NOT-USABLE file with the rules on the box and in this folder; the comment lines in
  tt-project/harness/bin/fasth3-lanes.txt (harness repo commit); fasth3-box-hours add yyz2-d26u08 1730 730; the
  `ROWS yyz2-d26u08 not usable` note; the note to Quad (reply to deac9656ee479c03); result.json (done, no_push,
  cells d26u08-proof, follow-ups: re-proof after Quad's word with `lane1730.sh proof` + `ready1730.sh put`; upstream
  note eebe7be430bfc39a).

## 20:57 PST 12-12: end state (hand-off done, not usable)

- Done: NOT-USABLE (evidence, re-proof command, box rules) on the box at /home/smarton/fasth3-d26u08/NOT-USABLE and here
  (notusable1730.sh put); lanes comment lines committed in the harness repo (82ac7fc0); box-hours 730 s; the
  `ROWS yyz2-d26u08 not usable` note; note to Quad 2b05593f5d34c1ac. No READY, no USABLE. Machine change 9775 stays
  open (the lane folder is kept for a re-proof; Quad was asked whether it wants it gone).
- lane1730.sh: the proof label is now T1730_PROOF_LABEL (default flashon-d26p, which has a record: use a new one).
- Next (a later task, after Quad's word): `T1730_PROOF_LABEL=flashon-d26q tt-project/t1730/lane1730.sh proof`, then
  `tt-project/t1730/ready1730.sh put` on BYTES_EQUAL; then weights (route decision) and the tip build.
- The files of this folder are not committed: tp-commit's `git add` is refused for a run without a worktree
  (upstream note eebe7be430bfc39a, open).
