# Task #1229: blx04 data folder, sixth pass (2026-12-03, times PST)

## Where it stands (06:10 PST 12-03, after the urgent update)

G here is df's and du's G (1024 M), the unit of the submit check.

- /home free: 385.3 G at 06:08 PST (394,501 M). It was 349.6 G at 05:56 PST and 345.1 G at 06:04 PST, then
  rose by about 40 G at 06:07 PST: the owners of the Sulphur 3 leaf (tasks #1187 and #1214, one 38.8 G leaf
  shared by reflink under `t1187/dit_cache` and `t1214/dit_cache`) emptied both folders themselves.
- Data folder: 1027.3 G at 06:08 PST (1,051,906 M); 1101.3 G at 05:56 PST.
- Submits are not refused (`fasth3-blx04-disk` exit 0 at 06:07 PST; it refuses under 300 G free or over
  1300 G in the data folder). A new leaf has room again, narrowly: it needs 372 G free and /home has 385 G.
  Task #1197's two leaves (124 G) need about 434 G: the second one does not fit yet.
- Freed by this task so far: 72.8 G by du, about 49.2 G real, in 9 deletes (7 at 05:12-05:17 PST, 2 at
  06:04 PST). The goal of 130 G is not met: nothing more may go under the rules.
- No notify sent: /home was never under 330 G in this run.

## The urgent update (run of 05:55-06:10 PST 12-03)

The coordinator's update: /home fell while task #1197 rebuilds leaves; free what the rules allow (now also
raw frame dumps of ended tasks whose encoded clips and measure rows are kept), list what is over 20 G
outside the rules, notify under 330 G. New open tasks #1230, #1231, #1232 (the last two have ended since
and hold no data folder); task #1230 reads the ErosMax (v1t) and ErosMax + Mystic leaves and the clips
under /home/smarton/fasth3/private/four-defaults/.

Inventory `p2/` (05:57-06:00 PST): `all-states.tsv`, `open-ids.txt` (76 open tasks), `du2.tsv` (two levels),
`second.tsv`, `files-big.tsv.gz`, `ext.tsv`, `btrfs-cand.tsv`, `links-all.tsv.gz`, `du1-0608.tsv` (top level
at 06:08 PST); `specs/` (the open tasks' records) and the two unpacked lists are on disk only.

What it found:
- No JIT cache or weight leaf of an ended task is left to delete: the rest are on the never-list or an open
  task names them (`t1123/jit`: task #1197's notes; `t1177/jit-main`: task #1200's prep1200.sh).
- The data folder had grown by 55 G since 05:20 PST, almost all of it shared bytes of open tasks (task
  #1214's copy of the Sulphur 3 leaf, 0 G of its own) plus clips and JIT caches of running jobs
  (`t1226/out` 9.0 G, `t1227` 1.7 G, `t1230` 7.4 G).
- Raw frame dumps of ended tasks: about 7 G in all. Deleted, 0.7 G: `t1151/out/mhf/frames` and
  `t1151/out/mlx/frames` (the lossless frames of done task #1151's two tt-metal main reference renders;
  each clip's mp4, json, results.jsonl and start noise stay beside it; check files
  `p2/check-t1151-mhf-frames.txt` and `p2/check-t1151-mlx-frames.txt`; rows in `tt-project/t1147/deleted.log`).
  Kept:
  - `t792/out/seam/o32/planes` and `o64/planes` (3.5 G, done task #792): no encoded clip beside them (only
    `check/` and `check.log`), and two links from `t914/rehearse/out` point at them.
  - `t1136/out/hf` and `t1136/out/lxe` (3 yuv, 1.1 G; done task #1136): no encoded clip beside them, and open
    task #1205's read-pre.log names `data/t1136/out/lx`.
  - `t1104/default` (2 yuv, 0.7 G; done task #1104): no encoded clip beside them.
  - `t1183/out/v1n.d` (2 yuv): 0 G of its own, a delete frees nothing.
  - `t1203/out`, `t1216/out`, `t1205/out`: tasks #1224 and #1226 read them. `t1060/out`: never-list.

Over 20 G and outside the rules, for the coordinator to decide (sizes are bytes on disk only there):

| Path under /home/smarton/fasth3/data | G | Owner | Why it stays; how it comes back |
|---|---|---|---|
| `t1060/dit_cache` | 114.1 | task #1060, done | never-list; base H3 LightX2V and HyperFlow leaves, open tasks #1200 and #1205 link in; one device job a leaf |
| `shared/v1tm025` + `shared/v1nm025` | 77.2 | shared | never-list; the ErosMax + Mystic 0.25 leaves task #1230 reads; one device job a leaf (38.6 G each) |
| `t772/dit_cache` | 66.8 | task #772, failed | never-list; about 28 task folders link in, open tasks #1200, #1205, #1226 among them; one device job a leaf |
| `ltx25` | 66.2 | LTX | the LTX stop: no file of LTX work is changed |
| `t1200/dit_cache-main-s3hf` | 62.1 | task #1200, open | an open task's folder; its owner removes it when its main-tree renders end |
| `t1123/h3-layout` | 61.7 | task #1123, done | task #1197 builds its two leaves from it; a CPU conversion from the model files |
| `t1125/comfy-models` | 53.4 | task #1125, done | never-list and the coordinator's keep word of 01:41 PST 12-03; one Hugging Face download, CPU only |
| `t1205/out` | 31.4 | task #1205, open | 29.9 G of it lossless frames of a running task; tasks #1224 and #1226 read its clips |
| `t875/jit` | 27.9 | task #875 | never-list; queued task #925 copies from it; the first device job of a tree compiles it again |
| `t498/text_encoders` | 24.5 | LTX | the LTX stop; hard-linked with `te0817` and `ltx25/text_encoders` |
| `gemma-3-12b-it` | 22.7 | shared | never-list; a gated download |

Under 20 G but the next real room: `t1196/out` 17.1 G and `t1189/out` 11.6 G (per-forward `.pt` row dumps of
done tasks #1196 and #1189; no open task names them; not one of the three classes the rules allow; a device
job each brings them back). Options A, B and C below still stand.

## Where it stood at 05:23 PST 12-03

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
or more in the data folder (ids not in `seen-ended.txt`); or once when /home falls under 330 G (the submit
floor is 300 G; until a file `low-seen` exists beside it). The 372 G line alone does not wake: /home is already under
it and nothing more may go, so it would wake a run every few minutes for nothing.

On a wake:
- "end of the watch": no run wakes. `end1229.sh` (the hand-off's `on_pass_cmd`, model-free, deletes nothing)
  reads /home and the data folder, adds an "End of the watch" section here, commits it and writes the task's
  done hand-off to the daemon's `$TTP_RESULT` from `handoff-base.json` (the static part: freed figures, cells,
  the list over 20 G). A failed reading, an uncommitted file of this task or a missing `$TTP_RESULT` makes it
  exit non-zero, which wakes a run with its lines.
- Before 12:00 PST `end1229.sh` changes nothing and exits 3, so the two wakes below reach a standard run.
  A run that deletes more updates `freed_line`, the `deletes` cell and the freed metrics in
  `handoff-base.json` and commits it.
- "repeat step 2" (needs a standard run): out dir `p3` (`p2` is the 05:57 PST inventory; copy its
  `links-all.tsv` and `names.done` or rebuild them); open tasks into `p3/open-ids.txt` from
  `ttp task FastH3 list --all`; for each newly ended task's JIT caches, weight leaves and lossless frame dumps,
  largest first: `bash tt-project/t1229/check1229.sh tt-project/t1229/p3 <absolute path>` must end
  `CHECK ok`, `lsof +D` empty, `ls` and `du` with the rm in one block, the rm with the typed-out path, then
  `tt-project/t1206/log1206.sh` and a tp-commit of `tt-project/t1147/deleted.log`. Then add the ids looked at
  to `seen-ended.txt`. The spec's never-list and the tasks #1224 and #1226 inputs (kept clips and frames of
  tasks #1203, #1205, #1216) stay. So do the leaves and clips task #1230 reads (ErosMax v1t and
  ErosMax + Mystic leaves wherever they are; `/home/smarton/fasth3/private/four-defaults/`) and the folders
  of every task open at that time (#1230 to #1234 and later ones).
- "under 330 G" (changed from 300 G at 06:08 PST 12-03 for the update's notify line): the same look as
  "repeat step 2"; if /home is still under 330 G after it, one
  `ttp notify --severity normal "blx04 disk: ..."` with the figure; then `touch tt-project/t1229/low-seen`
  and commit it.

## Wake of 07:03 PST 12-03 (third look, out dir `p3`)

The probe had passed while /home was under 372 G free: tasks #1187 and #1214 had ended since the inventory and
hold data (t1187 6.0 G, t1214 0.9 G). At 07:05 PST /home had 384.0 G free. Nothing was deleted:
- `t1187/jit-tip` (4.7 G by du; 1.1 G on disk only there, 3.6 G shared with reflink copies): the check stops
  (`p3/check-t1187-jit-tip.txt`). Queued task #1194's `tt-project/t1194/prep1194.sh` line 44 names it as its first
  JIT source (it falls back to `t1140/jit-tip`). An open task's file names it as an input, so it stays.
- `t1187/dit_cache` and `t1214/dit_cache` (0.2 G each: text encoder, vision tower, VAE and audio decoder parts;
  the Sulphur 3 leaf itself is gone): btrfs Exclusive 0, every byte is shared with other copies; a delete frees
  nothing.
- The rest is not one of the allowed classes: t1187's two tree copies (`land` 0.6 G, `tree-b6a77fd244e6`
  0.3 G), its clips and scores (`out`, `vb`, `sent`, `bg`); t1214's `tmp/selftest` (0.4 G of per-forward
  measure files) and `out` (0.2 G). The two `frames` folders hold one start picture each.
- Ids 1187 and 1214 are in `seen-ended.txt` now, so the probe does not wake for them again.

Changed since the 05:57 PST inventory: task #1205 is failed (it was open). Its folder holds 53.1 G: `out`
32.9 G (29.9 G lossless frames; tasks #1224 and #1226 read its clips) and three JIT caches 17.8 G (`jit` 7.3 G,
`jit-main` 6.3 G, `jit-s` 4.3 G). Failed is not done or cancelled, so the folder stays under the spec's rules;
the JIT caches are the next room if the coordinator says so (a tree's first device job recompiles each).
`handoff-base.json` carries this line.

The 06:10 PST update on tracked files: `tt-project/t1147/deleted.log` was this task's change (the two 06:04 PST
rows) and is committed; `tp-commit --check` at 07:04 PST lists only files of tasks #1226 and #1230.
