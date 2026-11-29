# t1007 notes (Sol on 15 s Mystic clips). This commit stays off the push branch: land code commits without it.

State at 21:00 PST 2026-11-28 (run 3585). Nothing measured, nothing landed. Deadline for a landing: 20:08 PST 11-29.

## Orders in force
- Spec, plus coordinator updates of 20:17 PST (exabox beside blx04) and 20:40 PST (cell order by sulphur's demand).
- Cell order: p4 = mystic-r2v5-15s-4-portrait (768x1344, 5 image references), p8 = the same at 8 steps,
  r4 = mystic-r2v-15s-4 (landscape, 1 reference), r8 (if p8 held); then t4 i4 t8 i8 (t2va text and start-frame) only
  while the budget allows: not queued, plans exist (follow-up in the hand-off).
- A reference bound goes to 15 s for a step count only when its portrait and landscape rows both hold; one commit each.
- No cell (e): Mystic Full (h3-10eros-max-mystic-nt, v1nm) does not run Sol at sulphur (h3.py SOL_MODES, config.py:2151).
- Mystic file: /home/sulphur/models/v1/v1tm.safetensors, 40222982784 bytes, fuse 0.75,
  sha256 2e280b958bd1635d8f6d1b4e671f82517f0e51af9ad1dd7e8c8c511c3917f0fa. Label every verdict "fuse 0.75".

## Premise (CPU, from the tree and t960's records)
- get_num_frames(15) = 362; every Mystic Sol bound in policy.py ends at 243 frames, so 15 s runs dense when
  H3_SOL_ATTN is unset, on both pipelines.
- 15 s shapes rendered in t960 (jobs 068 ref2va, 077 t2va), landscape, 1 reference. Portrait with 5 references at 15 s
  has never run in our tree: if it does not render, stop and report what fails.

## Detached jobs (started by run 3585; logs and rc files in tt-project/state/runs/3585/)
- chain1007b: blx04 chain, labels p4 p8 r4 r8, retries its submit behind sulphur's test hold (set 19:38 PST, ends by
  01:38 PST 11-29). Files tt-project/t1007/chain1007b.{log,state,results,<label>.end,done}.
  Clips: /home/smarton/fasth3/data/t1007/out-d80644b84b67/<cell>/, job logs in batch-<label>/.
- xchain1007b: exabox chain. First copies the Mystic file in 32 MiB pieces over the shared connection to the shared
  folder /data/smarton/fasth3/models/10eros-max-mystic/ (1.6 MB/s: about 7 h, to about 03:40 PST; joined and
  sha256-checked there: v1tm.safetensors.sha256ok), then a warm job (converts the weights into dit_cache/eros) and the
  cells p4 p8 r4 r8 as 30 min Slurm jobs through tt-project/exabox/submit.sh. Files xrun-<label>.run, xchain.results,
  xchain.done; fetched runs under /home/smarton/fasth3/data/exabox/<run>/.
- A cell runs on one box only: claim files tt-project/t1007/taken-<label> (claimlib.sh).
- post1007: per label, once its job ended: clip table, background rows (t990 bgstab.py), VBench (fasth3-score --list).
  Results /home/smarton/fasth3/data/t1007/post/<label>.{where,table.txt,bg.jsonl,vb.txt,done}.
- Wait probe: tt-project/t1007/wake1007.sh.

## Next steps (the wake)
1. Stop condition first. Then read post/p4.* (and chain logs if a job failed: quote the last 20 lines and first error).
2. Per cell still to do: frames and the side-by-side sheet under /home/smarton/fasth3/private/sol-mystic-15s-sheet/
   (tools: tt-project/t979/frames979.py, sheet979.py, audio979.py; copy what is needed into tt-project/t1007), audio
   by its own quality, reconcile line (fasth3_ab.py table --reconcile dense sol forwards | fasth3-reconcile).
3. When p4 and r4 both hold: policy.py SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC][("reference", 4)] to
   get_num_frames(15), host test failing on the base, named host tests, ttp checks --target origin/ltx-rt, ponytail
   lane, one default-path device run (H3_SOL_ATTN unset) on the landing head, size check, ttp push --detach,
   ttp note "landed: ...", reply to sulphur (ttp note --reply 77fab95792b0a9ad), fasth3-gap-row. The same for 8 steps
   with p8 and r8. A cell that swims: land nothing, numbers and sheet to the coordinator and sulphur at once.
4. Relaunch after a reboot: the same ttp detach lines (chains adopt their state):
   ttp detach chain1007b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1007/chain1007.sh b d80644b84b67322933c3d5676b4dfa07883f37bd p4 p8 r4 r8
   ttp detach xchain1007b --idle-ok "waits on the exabox copy and Slurm jobs" -- bash tt-project/t1007/xchain1007.sh warm p4 p8 r4 r8
   ttp detach post1007 --idle-ok "waits on the cells' device jobs, then on scoring places" -- bash tt-project/t1007/post1007.sh p4 p8 r4 r8

## Ledger
- blx04 #6625 /home/smarton/fasth3/data/t1007 (jit/ is hard links to t979's kernel cache: never rewrite a file there
  in place); blx04 #6628 the sheet folder; exabox #6627 the shared Mystic folder and trees/t1007.
- blx04's FastH3 data folder: 796 G of the 800 G submit limit (was 803 G before the jit relink).

## Dead ends
- No delta basis for the copy: v1 Turbo (HF hybrid file) shares 1.7 G of 40.2 G with v1tm, beta7 Turbo 0.2 M.
- One lint dry run used the test variable FASTH3_USERS_FIRST_HOLDS (nothing submitted). Never set it for a submit.
