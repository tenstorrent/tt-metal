# Task #1229: blx04 data folder, sixth pass (2026-12-03, times PST)

## Where it stands (05:23 PST 12-03)

- Freed: 72.1 G by du, about 48.5 G of real room (the sum of the `df` differences, 49620 M), in 7 deletes
  between 05:12 and 05:17 PST. The goal of 130 G is not met: nothing more may go under the spec's rules.
- /home free: 311.2 G at 05:12 PST before the first delete (it had fallen from 388.6 G at 04:38 PST: task
  #1200 built a 62.1 G leaf at about 05:00 PST), 358.6 G at 05:17:44 PST after the last, 357.0 G at 05:20 PST,
  355 G at 05:23 PST (running tasks write).
- Data folder: 1045.9 G at 05:17 PST (1081.1 G at 04:38 PST), 1046.0 G at 05:20 PST.
- Submits are not refused (`fasth3-blx04-disk` exit 0 at 05:20 PST). A new leaf does not have room: it needs
  372 G free before its build and /home has 355 G. Task #1197's two leaves (124 G) need about 434 G free before
  the first of them, so about 79 G more than now.
- Step 4 applies: the proposal below is for the coordinator. Step 5: waiting on `wake1229.sh`.

## The submit check's two lines

`tt-project/harness/bin/fasth3-blx04-disk` (lines 10 and 12): exit 75 when `df -BG --output=avail /home` gives
under 300 ("needs 300"), and exit 75 when `timeout 120 du -sxBG /home/smarton/fasth3/data` gives over 1300
("limit 1300"). A scan that times out is unknown, not a refusal. The 1150 G of this task's spec is not in the
script: it is in the watcher's text in `tt-project/harness/schedules.json` (lines 72 and 74), which is out of
date against the script's 1300.

## Inventory (step 1, 05:05 PST; records in `p1/`)

`p1/du2.tsv` (du, two levels), `p1/top.tsv` and `p1/top-states.tsv` (top folders with owner task and state),
`p1/btrfs-cand.tsv` (bytes total / exclusive / shared of the candidates' subfolders), `p1/holders.tsv` (the
largest holders, with the task folders that link into each), `p1/open-ids.txt` (74 open tasks),
`p1/names-<folder>.txt` and `p1/links-<folder>.txt` (files of tasks and symlinks that name a folder),
`p1/changes-blx04.txt` (the machine-change ledger).

Top folders (G by du; owner; state): t1060 118.0 (#1060 done), shared 77.2, t1200 70.6 (#1200 running), t772
70.0 (#772 failed), t1123 69.6 (#1123 done), ltx25 66.2, t1125 59.6 (#1125 done), t1205 51.8 (#1205 running),
t1203 47.3 before the delete (#1203 done), t940 45.2 (#940 done), t1187 44.5 (#1187 queued), t807 39.6 (#807
done), t875 29.0 (#875 done), t1189 24.9 (#1189 done), t498 24.5 (#498 done, LTX), gemma-3-12b-it 22.7, t1196
17.3 (#1196 done), t1029 16.3 (#1029 done), t1124 15.1 (#1124 done), t1081 12.1 (#1081 done).

## Deletes (step 2; each line also in `tt-project/t1147/deleted.log`)

| path under /home/smarton/fasth3/data | du | btrfs exclusive | time | /home free M before -> after |
|---|---|---|---|---|
| t1203/dit_cache/minimax-h3/comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln | 38.6 G | 38.6 G | 05:12:48 | 318622 -> 357355 |
| t1189/jit | 8.0 G | 1.2 G | 05:14:46 | 356664 -> 357684 |
| t1203/jit | 5.0 G | 1.0 G | 05:14:54 | 357684 -> 358689 |
| t1216/jit | 5.0 G | 1.7 G | 05:15:33 | 358425 -> 360113 |
| t1189/jit-tip | 4.6 G | 1.4 G | 05:15:39 | 360113 -> 361571 |
| t1124/jit | 8.0 G | 1.2 G at the check | 05:17:16 | 361519 -> 364300 |
| t1124/jit-main | 2.9 G | 2.9 G | 05:17:23 | 364300 -> 367235 |

- Tasks #1203, #1189, #1216 and #1124 are done. Each target: `check1229.sh` (no file of an open task names
  it, no symlink into it), `lsof +D` empty, `ls` and `du` in the same block, then rm with the literal path.
  Records: `p1/check-*.txt`.
- Rebuild: the 10Eros leaf by one device job from
  `/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors` (present, 40265608072
  bytes); a JIT cache by the first device job of its tree.
- Two checks stopped and were read by hand: t1124/jit and t1124/jit-main. The check stops when a file of a task
  with a queued broker job sets a variable to a whole data folder; `tt-project/t1200/refrun1200.sh:17` sets
  `R=/home/smarton/fasth3/data/t1124`. The script uses only `$R/ex4-prompt.txt`, `$R/ex4-first-448x256.png`,
  `$R/venv-ref` and `$R/src-gh-hyperflow` (lines 19, 20, 49, 50), none under jit or jit-main. The reading is
  written into both check files.
- t1189/jit and t1189/jit-tip: task #1209's notes (00:15 PST 12-03) had them under "Never". This task's spec
  does not list them, task #1189 is done, no open task's file names them and nothing linked into them, so they
  went (2.6 G of real room).
- No folder was removed whole, so no machine-change entry was ended or edited (the entries of the data folders
  t1124, t1189, t1203 and t1216 stay: #6919, #7078, #7132, #7147).

## Kept, and why

- t1123/jit (2.4 G exclusive): open task #1197's notes name it. t1177/jit-main (0 exclusive): task #1200's
  `prep1200.sh` names it.
- t1123/h3-layout 61.7 G: the input task #1197 (queued) rebuilds its two leaves from.
- t1196/out 17.1 G and t1189/out 11.6 G: per-forward row dumps (.pt) of done tasks, none of the three classes
  the spec allows (JIT caches, weight leaves, lossless frame dumps).
- t1081/exports 9.4 G (144 mp4 clips, not lossless frame dumps); t764/masks 8.5 G (specs of open tasks #904 and
  #905 name it); t1136/out 5.8 G (open task #1205's read-pre.log names `data/t1136/out/lx`); t1216/out,
  t1203/out, t1124/out (task #1224 reads their clips and frames); t498/text_encoders 24.5 G (LTX stop);
  t1190/keep 4.2 G.
- Everything on the spec's never-list, and every folder of an open task.

## Proposal to the coordinator (step 4): the largest holders

G = btrfs exclusive bytes (what a delete would give back). A leaf rebuild is one blx04 device job (a cold
weight build, inside the 600 s job cap) plus its wait in the broker's queue; no time for it is on record here.

| # | holder | G | owner task | why kept | cost of a rebuild |
|---|---|---|---|---|---|
| 1 | t1060/dit_cache | 114.1 | #1060 (done) | never-list; the base H3 LightX2V and HyperFlow leaves; open tasks #1205 and #1200 link into it | one device job a leaf; every task that links it stops meanwhile |
| 2 | shared (v1tm025, v1nm025) | 77.2 | none (shared; linked from done tasks #979, #1070, #1115, #1007, #940, #1143) | never-list | one device job a leaf (38.6 G each) |
| 3 | t772/dit_cache | 66.8 | #772 (failed) | never-list; about 28 task folders link into it, open tasks #1226, #1205, #1200 among them | device jobs; not while those run |
| 4 | ltx25 | 66.2 | LTX work | LTX stop: no LTX file changes | - |
| 5 | t1200/dit_cache-main-s3hf | 62.1 | #1200 (running) | open task, built at about 05:00 PST | goes when task #1200 ends |
| 6 | t1123/h3-layout | 61.7 | #1123 (done) | task #1197 builds its two leaves from it | a CPU conversion from the model files; removing it stops task #1197 |
| 7 | t1125/comfy-models | 53.4 | #1125 (done) | never-list; the coordinator's word of 01:41 PST 12-03 ("keep data/t1125, whatever the room") | a download from Hugging Face, CPU only, no device job |
| 8 | t1187/dit_cache (Sulphur 3 leaf) | 38.6 | #1187 (queued) | open task | goes when task #1187 ends |
| 9 | t1205/out | 31.4 | #1205 (running) | open task | goes when task #1205 ends, if no later task reads the clips |
| 10 | t875/jit | 27.9 | #875 (done) | never-list; task #925 (queued) copies from it | the first device job of that tree compiles it again |

Next in size: t498/text_encoders 24.5 (LTX stop), gemma-3-12b-it 22.7 (never-list; a gated download),
t1196/out 17.1, t1029/jit 12.1 (never-list), t1189/out 11.6. t940/dit_cache and t807/dit_cache show 38.6 G
each by du but hold 0 G of their own (all bytes shared with other copies): deleting them frees nothing.

What would reach 130 G (81.5 G more), cheapest first:
- A. t1125/comfy-models, 53.4 G: no symlink into it and no file of an open task names data/t1125 (grep of the
  open tasks' folders and specs, 05:22 PST). It needs the coordinator to take back its keep word. Cost: one
  download.
- B. t1196/out 17.1 G and t1189/out 11.6 G: row dumps of done tasks #1196 and #1189; no open task's folder or
  spec names them. It needs the row dumps added to the allowed classes. Cost: those tasks' device jobs again if
  the rows are ever needed.
- A and B together give 82.1 G: 130.6 G with what is done.
- C. The two shared Mystic leaves, 77.2 G, if no variant work needs them warm. Cost: one device job each.
- Else wait: 132.1 G comes free when tasks #1200, #1187 and #1205 end (rows 5, 8, 9).

## The watch (step 5)

`wake1229.sh` (read-only, about 1 s): exit 0 at 12:00 PST 12-03 (epoch 1796328000); or when room is short
(/home under 372 G free or the data folder over 1120 G) and a task that ended after the inventory holds 200 M
or more in the data folder (ids not in `seen-ended.txt`); or once when /home falls under the 300 G submit
floor (until a file `low-seen` exists beside it). The 372 G line alone does not wake: /home is already under
it and nothing more may go, so it would wake a run every few minutes for nothing.

On a wake:
- "end of the watch": read /home (`df -BM --output=avail /home`) and the data folder
  (`tt-project/harness/bin/fasth3-cpu timeout 120 du -sxBM /home/smarton/fasth3/data`), add an End section here,
  commit, hand off done.
- "repeat step 2" (needs a standard run): out dir `p2`; open tasks into `p2/open-ids.txt` from
  `ttp task FastH3 list --all`; for each newly ended task's JIT caches, weight leaves and lossless frame dumps,
  largest first: `bash tt-project/t1229/check1229.sh tt-project/t1229/p2 <absolute path>` must end
  `CHECK ok`, `lsof +D` empty, `ls` and `du` with the rm in one block, the rm with the typed-out path, then
  `tt-project/t1206/log1206.sh` and a tp-commit of `tt-project/t1147/deleted.log`. Then add the ids looked at
  to `seen-ended.txt`. The spec's never-list and the tasks #1224 and #1226 inputs (kept clips and frames of
  tasks #1203, #1205, #1216) stay.
- "under the 300 G submit floor": the same look as "repeat step 2", then `touch tt-project/t1229/low-seen`
  and commit it.
