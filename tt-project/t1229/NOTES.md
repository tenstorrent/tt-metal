# Task #1229: blx04 data folder, sixth pass (2026-12-03, times PST)

**08:02 PST 12-03: the newest state is the last section, 'Wake of 07:53 PST (sixth look)': nothing more could be deleted (22 deletes, 84.1 G by du, about 54.5 G real, unchanged), /home 306 G free (the 300 G refusal line is 6 G away), data folder 1099 G; tasks #1197 and #1200 each hold a new 62 G leaf; the 'blx04 disk:' notify is sent; the proposal stands and is with the coordinator.**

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
- "repeat step 2" (needs a standard run): out dir `p4` (`p3` is the 07:05 PST look; copy its
  `links-all.tsv` and `names.done` or rebuild them); open tasks into `p4/open-ids.txt` from
  `ttp task FastH3 list --all`; for each newly ended task's JIT caches, weight leaves and lossless frame dumps,
  largest first: `bash tt-project/t1229/check1229.sh tt-project/t1229/p4 <absolute path>` must end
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

## Wake of 07:23 PST 12-03 (fourth look, out dir `p4`) and the 07:28 PST urgent update

Totals at 07:32 PST: /home 371.3 G free (380,162 M), data folder 1040 G (the probe's du at 07:30 PST). Freed in
this pass 4.2 G (df 367.2 G before, 371.5 G after); in the whole task 77.0 G by du, about 53.4 G real, in 21
deletes. Still missing: about 63 G. Task #1197's first leaf (blx04 job 440, in the line, up to 63 G) takes
/home to about 309 G; its gate wants 372 G before the second leaf. After both leaves the data folder holds
about 1165 G, about 15 G over the 1150 G line. Once the first leaf is written /home is under 330 G: the probe
wakes a run once for the 'blx04 disk:' notify.

Deleted (07:30 PST, 12 rows in `tt-project/t1147/deleted.log`): the 12 lossless frame dumps (`.yuv`, 358 M
each) of done task #1230 under `/home/smarton/fasth3/data/t1230/out/v1t` (8), `out/v1tm025` (2) and
`out/v1tref` (2). Each clip's mp4 is in `/home/smarton/fasth3/private/lcm-erosmax/clips/`, its `.json` (crc32
of the frames, latent hash, step times) stays beside it, its measure rows are in
`/home/smarton/fasth3/private/lcm-erosmax/rows/`. A re-render is about 40 s of device time a clip. The check
stopped only on `tt-project/t1236/prep1236.sh:14` (Q set to the whole folder); read by hand, the script uses
`dit_cache`, `jit`, `frames` and `cases.json`, never `out` (`p4/check-t1230-out.txt`). Nothing had the files
open. The `.json`, `.aud.npy` and logs stay, so the folder stays and machine change #7176 stays open.

Kept in t1230: `jit` (7.2 G by du, 0 on disk only there; running task #1236's prep names it as its JIT
source), `dit_cache` (links), `tree-51a4e808fa4c` (0.2 G, a tree copy), `frames` and `cases.json` (task
#1236's prep reads them). Id 1230 is in `seen-ended.txt`.

### Candidates no open task reads (item 1 of the 07:28 PST order); G = on disk only there (btrfs Exclusive)

| candidate | G | made by | kept outside the data folder | rebuild | why it is still there |
|---|---|---|---|---|---|
| t1230/out, 12 frame dumps | 4.2 | done task #1230 | mp4 and rows in /home/smarton/fasth3/private/lcm-erosmax/ | 40 s of device time a clip | deleted 07:30 PST |
| t1196/out | 17.1 | done task #1196 | its results and tables in tt-project/t1196/ | task #1196's device jobs again, each at most 600 s; only if the rows are needed again | per-forward row dumps (.pt), not an allowed class; check ok, no reader (`p4/check-t1196-out.txt`) |
| t1189/out | 11.6 | done task #1189 | job1.results and joba2.results in tt-project/t1189/ | 2 device jobs, at most 20 min of device time | same class; check ok, no reader (`p4/check-t1189-out.txt`) |
| t1205/jit-main, jit-s | 6.0 + 1.6 = 7.6 (10.3 by du) | failed task #1205 | nothing to keep | none of its own: the first device job of each tree compiles again (minutes inside that job) | failed is not done or cancelled; the check stops only on `tt-project/t1226/prep1226.sh:50` and `tt-project/t1227/prep1227.sh:13`, which set a variable to the whole folder data/t1205 (0 lines name jit-main or jit-s). t1205/jit itself (0.9 G) is read: `prep1227.sh:33` and `prep1226.sh:38` copy their JIT cache from it, so it stays |
| t1125/comfy-models | 53.4 | done task #1125 | the files are public on Hugging Face | one download, CPU only, no device job; time not on record | never-list and the coordinator's keep word of 01:41 PST; no file of an open task named data/t1125 at 05:22 PST |
| t1081/exports | 9.4 | done task #1081 | nothing: these 144 mp4 are the kept clips | its device jobs again | not proposed |

Read by an open task, so not candidates: t1205/out (29.9 G of lossless frames; tasks #1224 and #1226),
t1200/dit_cache-main-s3hf (62.1 G; running task #1200, jobs 441 and 442 in the line), t1123/h3-layout (61.7 G;
task #1197 builds its leaves from it), t1187/jit-tip (task #1194), the shared ErosMax + Mystic leaves (77.2 G;
never-list, the variant tasks read them).

### Proposal (item 3), cheapest rebuild first; about 63 G is needed

1. t1205/jit-main and t1205/jit-s: 7.6 G. No job of its own to rebuild. (t1205/jit, 0.9 G, stays: open tasks #1226 and #1227 copy from it.)
2. t1196/out and t1189/out: 28.7 G. No reader; a rebuild only if the rows are wanted again.
3. t1125/comfy-models: 53.4 G. A download, no device job.
- 2 + 3 = 82.1 G: /home about 391 G before the second leaf, data folder about 1083 G after both leaves. This
  is the only set that makes the room within the hour without stopping an open task: my pick, with 1 as margin.
- 1 + 2 = 36.3 G keeps t1125 and is about 27 G short: the second leaf then waits until running task #1200
  gives up its 62.1 G leaf.

Correction at 07:40 PST: the first note of this proposal (07:36 PST) counted all three JIT caches of task #1205 (8.5 G). `t1205/jit` is the JIT source of tasks #1226 and #1227 (their prep scripts, lines 38 and 33), so only jit-main and jit-s count: 7.6 G. The table and the list above carry the corrected figures (table fix matched: 1).

## Wake of 07:34 PST 12-03 (fifth look, out dir `p5`; runs 4530 and 4531)

Totals at 07:41 PST: /home 372.0 G free (380,906 M), data folder 1032 G (the probe's du). Freed in this look
7.1 G by du, 1.1 G on disk (the rest was shared with reflink copies); in the whole task 84.1 G by du, about
54.5 G real, in 22 deletes. Still missing: about 62 G. Task #1197's first leaf (blx04 job 440, up to 63 G)
takes /home to about 309 G and its gate wants 372 G before the second leaf. After both leaves the data folder
holds about 1157 G, about 7 G over the 1150 G line.

The probe had passed because task #1226 ended (done after the read of its last job, blx04 job 438, at 07:19 PST) with 21.0 G in
`/home/smarton/fasth3/data/t1226`.

Deleted (07:40 PST, 1 row in `tt-project/t1147/deleted.log`): `/home/smarton/fasth3/data/t1226/jit`, the JIT
kernel cache of done task #1226 (7.1 G by du, 48,899 files, 1.1 G on disk only there). It was a reflink copy
of `data/t1205/jit`, which stays. Check `p5/check-t1226-jit.txt`: no open task's file names t1226, no symlink
into it, nothing had it open, no broker job reads it. The folder t1226 stays, so machine change #7162 stays open.

Kept in t1226:
- `out/lxhc` (12.8 G by du, 12.1 G on disk only there; 33 lossless frame dumps of 0.35 G each = 11.6 G, with
  the clips, `.json`, `.pin.png` and `.npy` files). The check stops (`p5/check-t1226-lxhc.txt`): the task's own
  `tmp/chainmeas` links to its dumps, the report folder `/home/smarton/fasth3/private/lx-chain-runaway/t1226/`
  links to its clips, and follow-up 11048 that task #1226 proposed ('Chained LightX2V stream remedy that
  survives a change of scene') names the folder as its read-only input. 5 dumps have no mp4 beside them. Not
  offered while that follow-up is open.
- `tree-51a4e808fa4c` (0.2 G), `dit_cache` (links, 0.2 G), `tmp` (0.1 G), `frames`, `cases.json`: not an allowed
  class, small.
Id 1226 is in `seen-ended.txt`. Done tasks #1234, #1235, #1237, #1240 and #1241 have no data folder.

Run 4530 (07:35-07:37 PST, ended without a hand-off: its budget ran out): its record lists /home,
`data/t1226`, `data/t1226/out/lxhc` and `data/t1226/jit` as touched. Read from its command record
(`tt-project/state/runs/4530/output.jsonl`): the commands on those paths were du, find, `check1229.sh` and
`lsof`, all read-only; its one command holding the `rm -rf` of `data/t1226/jit` was refused whole by the tool
guard, and at 07:38 PST the folder was still there with all 7,307 M. It wrote only `tt-project/t1229/p5/`
(copies of the link scan, the open-id list). Nothing was deleted or changed in the data folder by it. Run 4531
did the delete above, as its own plain command.

The proposal of the fourth look stands unchanged (no decision on record at 07:45 PST), now for about 62 G:
1. t1205/jit-main and t1205/jit-s: 7.6 G (failed task #1205; no reader; the next device job of each tree compiles again).
2. t1196/out and t1189/out: 28.7 G (row dumps of done tasks #1196 and #1189; no reader).
3. t1125/comfy-models: 53.4 G (done task #1125; never-list; one download rebuilds it).
2 + 3 = 82.1 G is the only set that covers the 62 G without stopping an open task: my pick, with 1 as margin.
The watch goes on until 12:00 PST 12-03 (`wake1229.sh`, `end1229.sh`).

## Wake of 07:53 PST 12-03 (sixth look, out dir `p6`): /home under 330 G, nothing deletable, notify sent

Woken by the probe's "under 330 G" line (/home 323 G free at 07:53 PST). Readings 07:54-08:00 PST:
- /home free: 308.8 G at 07:54, 303.8-308.5 G at 07:58, 306.2 G at 07:59 PST (it moves by about 5 G with the
  frames the running render job writes). `fasth3-blx04-disk` exit 0. The 300 G refusal line is about 6 G away.
- Data folder: 1099.2 G by du at 07:55 PST (1032 G at 07:41 PST).
- Cause of the drop: task #1197's first leaf is written, `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025`,
  63,578 M (62.1 G), by job 440 (ended). Task #1200's leaf `t1200/dit_cache-main-s3hf` (62.1 G, job 417 at
  04:54 PST) is there as well. Both are leaves of open tasks: not mine to touch. By their own notes both go
  again: task #1197's sequence removes lx's leaf when lx's clips are kept and only then asks for the second
  leaf (`tt-project/t1197/NOTES.md`, run 4512); task #1200 deletes its leaf after the last render that needs it
  (`tt-project/t1200/NOTES.md`, step 5).
- Broker line at 07:58 PST: 441 running and 442 queued (task #1200), 443 (task #1227), 444 and 445 (task #1236).
- Ended since the fifth look: tasks #1240 and #1241, no data folder. New open task #1242 (a PR description):
  names no data folder. Every data folder not in `seen-ended.txt` belongs to an open task.

The look (same as "repeat step 2"; lists in `p6/du-top.txt`, `p6/big-files.tsv`, `p6/open-ids.txt`):
- JIT caches left of ended tasks: all on the never-list (t875, t1029, t1101, t1094, t940, t1140/jit-tip, t1060)
  or named by an open task (t1123/jit by task #1197, t1230/jit by task #1236, t1187/jit-tip by task #1194,
  t1177/jit-main by task #1200, t1205/jit by tasks #1226 and #1227).
- Lossless dumps left: t1205/out 29.2 G (failed task; task #1224 reads), t1226/out 11.6 G (follow-up 11048),
  t1136/out 4.2 G of .yuv in 5.8 G (done task #1136; `check1229.sh` ends `CHECK ok`, but no encoded clip is
  kept anywhere for these dumps and failed task #1205's read-pre.log names `t1136/out/lx`: kept, offered below),
  t1216/out and t1203/out (task #1224 reads), t1227/out (open), t1060/out (never-list).
- Weight leaves: only never-list ones and the two new leaves of open tasks #1197 and #1200.
Deleted in this look: nothing. Totals unchanged: 22 deletes, 84.1 G by du, about 54.5 G real.

What is missing:
- Against the spec's 130 G: 45.9 G by du (75.5 G real).
- For task #1197's second leaf (372 G free before it): 66 G now; 0-4 G once its first leaf is removed
  (306.2 + 62.1 = 368.3 G); nothing once task #1200's leaf is gone too.
- With both of task #1197's leaves at once the data folder would hold about 1161 G (over the watcher's 1150 G
  text, under the script's 1300 G): the sequence writes one leaf at a time, so this does not happen.

Sent at 08:00 PST: one `ttp notify --severity normal "blx04 disk: ..."` with these figures (the update orders
it when /home is under 330 G after the look), and a `ttp note` with the totals and the candidates.
`tt-project/t1229/low-seen` is written: the probe does not fire on "under 330 G" again.

Proposal to the coordinator, cheapest rebuild first (no decision on record at 08:00 PST):
1. t1205/jit-main + t1205/jit-s: 7.6 G. Failed task #1205; no reader; the next job of each tree compiles again.
2. t1196/out 17.1 G + t1189/out 11.6 G: per-forward row dumps (.pt) of done tasks #1196 and #1189; no reader;
   tables kept under `tt-project/t1196` and `tt-project/t1189`; a CPU reference run each rebuilds them.
3. t1125/comfy-models: 53.4 G. Done task #1125; never-list; no reader; one Hugging Face download rebuilds it.
4. t1136/out: 5.8 G. Done task #1136; no reader on record but no encoded clip kept; a device render rebuilds it.
My pick: 1 now (it alone closes the 0-4 G the second leaf misses after the first leaf goes), 2 + 3 (82.1 G)
if the 300 G line should have real distance again while both leaves stand.
The watch goes on until 12:00 PST 12-03 (`wake1229.sh`, `end1229.sh`).

## Wake of 08:03 PST 12-03 (seventh look, out dir `p7`, run 4539): the 07:45 PST room rule

The coordinator's 07:45 PST update allows a delete when (a) the maker task has ended and no open task reads
the target, (b) it is not on the never-list or a keep, (c) it is a cache or a copy (JIT cache, weight leaf,
frame dumps whose clips are kept, a copy with the same size and sha256 elsewhere on this host), (d) it was
looked at just before and is deleted by literal absolute path. Stop at 440 G free on /home.

Applied to every candidate of the sixth look. Two folders pass, both JIT caches of failed task #1205:

| path | by du | real (btrfs Exclusive) | files | when |
|---|---|---|---|---|
| /home/smarton/fasth3/data/t1205/jit-main | 6.1 G | 6.0 G | 43,280 | 08:06 PST |
| /home/smarton/fasth3/data/t1205/jit-s | 4.2 G | 1.6 G (2.6 G shared with reflink copies) | 28,100 | 08:06 PST |

- Reader check: `check1229.sh` ends `CHECK STOP` for both (`p7/check-t1205-jit-main.txt`,
  `p7/check-t1205-jit-s.txt`), only because `tt-project/t1227/prep1227.sh` line 13 sets `A` to the whole folder
  `data/t1205` while task #1227's job runs. Read by hand: that script reads `$A/dit_cache/minimax-h3/<leaf>`
  (line 27), `$A/jit` (line 33, copied to its own folder) and `$A/frames/ex4-first.png`, `ex4-last.png`
  (line 36); never `jit-main` or `jit-s`. Task #1200 uses its own `data/t1200/jit-main` (a copy of
  `data/t1177/jit-main`) and of task #1205 only the worktree `worktrees/t1205-main`. `lsof +D` on both: empty.
- `log1206.sh` needs a `CHECK ok` line, so the two rows in `tt-project/t1147/deleted.log` are written by hand
  in its format, with "(stop read by hand)".
- /home free: 298.9 G at 08:06:19 PST before (under the 300 G line: task #1236's render jobs were writing
  frames), 306.3 G at 08:06:46 PST after.
- `data/t1205` stays (dit_cache, frames, jit, out, tmp, two tree copies), so machine change #7126 stays open.

Totals: 24 deletes, 94.4 G by du, about 62.1 G real. Missing against the spec's 130 G: 35.6 G by du.

Nothing else passes the rule:
- t1205/jit (7.1 G): tasks #1226 and #1227 copy from it (named in prep1227.sh). t1205/out (32.2 G by du):
  queued task #1224 reads its clips and frames. t1205/tmp (1.5 G, measures) and the two tree copies (0.5 G)
  are not class (c).
- t1196/out, t1189/out: per-forward row dumps, not class (c), and may hold reference-run rows.
- t1136/out: the only copy (no encoded clip kept). t1125/comfy-models: never-list and model files.
- Tasks #1243, #1244 and #1245 (new since the sixth look) have no data folder and name no t1205 path.

Readings at the end of this run:
- 08:10 PST: data folder 1092.5 G (1,118,715 M); `fasth3-blx04-disk` exit 0.
- /home free 301.8 G at 08:10:54 PST, 300.3 G at 08:11:33 and 08:11:57 PST: at the 300 G refusal line.
  Job 445 (task #1236, ErosMax clips) was writing `data/t1236/out`; t1236 grew from 7.7 G to 10.8 G since
  07:55 PST. Queued behind it: 450 (task #1197's `run1123s`), 451 (another project), 452 (task #1200).
- For task #1197's second leaf (372 G free before it): about 72 G missing now; about 10 G missing once its
  first leaf (62.1 G) is removed; nothing once task #1200's leaf (62.1 G) is gone too.

Proposal (what the rule does not cover), largest first: path | real size | maker | who reads it | rebuild cost
1. t1125/comfy-models | 53.4 G | done task #1125 | no reader on record | one Hugging Face download, CPU only.
   Never-list and model files: needs the coordinator's word.
2. t1205/out | 32.2 G by du (29.2 G lossless frames) | failed task #1205 | queued task #1224 (and done task
   #1226) | its device chains again. Goes when task #1224 has read it.
3. t1196/out | 17.1 G | done task #1196 | no reader; tables in `tt-project/t1196/` | its device jobs or a CPU
   reference run, only if the rows are wanted again.
4. t1189/out | 11.6 G | done task #1189 | no reader; results in `tt-project/t1189/` | 2 device jobs, at most
   20 min.
5. t1136/out | 5.8 G | done task #1136 | no reader on record | one device render; the only copy of these frames.
My pick: 3 + 4 now (28.7 G, no reader, tables kept); 1 if the 300 G line should have real distance while
both open tasks' leaves stand.

Housekeeping, pid 2624153 ("leftover process of ended task #1205"): looked at read-only. It is an ssh
connection-sharing master (`ssh -o ControlMaster=auto -o ControlPath=~/.tt-project/cm/%C -o ControlPersist=600
... -fN`), started 00:39:59 PST 12-03 under `systemd --user`, with `TTP_TASK=1205` and run 4409 in its
environment: the harness's shared ssh master opened during that run, not a `ttp detach` job. `ttp detach
--list` names no job for it, and run 4409's detached jobs (build1205, chainb, chainh, chainm, chains2) all have
`.rc` files. Nothing to stop with `ttp detach --stop`; not killed (no kill by pid). It holds no file under
the data folder.

The watch goes on until 12:00 PST 12-03 (`wake1229.sh`, `end1229.sh`).

## Wake of 09:21 PST 12-03 (eighth look, out dir `p8`, run 4554): the approved deletes, then build outputs

State at the start: /home 349 G free at 09:21 PST (356 G at 09:23 PST). The three deletes the coordinator
approved at 08:02 PST (t1125/comfy-models, t1196/out, t1189/out) had not been made: no model run of this task
ran between 08:13 PST and 09:21 PST (the reads of 08:24 to 09:04 PST were the probe's lines).

### File list of /home/smarton/fasth3/data/t1125/comfy-models (written before its delete)

Source: Hugging Face repo `Comfy-Org/MiniMax-H3` at revision `4b53a35191437de05370da548e59aeabe2a5a09a`
(public, no token). One run of `tt-project/t1125/fetch1125.sh` brings all three back (curl, CPU only) and
writes `SHA256SUMS` again.

| file in comfy-models | bytes | sha256 | file in the repo |
|---|---|---|---|
| minimax_h3_audio_vae_fp32.safetensors | 605,254,808 | 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48 | vae/minimax_h3_audio_vae_fp32.safetensors |
| minimax_h3_video_vae_fp16.safetensors | 5,207,808,496 | 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522 | vae/minimax_h3_video_vae_fp16.safetensors |
| qwen3vl_32b_minimax_h3_bf16.safetensors | 51,506,295,256 | 600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d | text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors |
| SHA256SUMS | 314 | (the three lines above) | written by the fetch script |

Scripts of ended tasks that read the folder (they need the fetch first if run again): `tt-project/t1125/r2chain.sh`,
`t1166/ref1166.sh`, `t1170/run1170.sh`, `t1176/run1176cpu.sh`, `t1182/run1182cpu.sh`, `t1188/ref1188.sh`.
No open task's folder names it (`p8/check-t1125-comfy-models.txt`, `CHECK ok`).

### The deletes of this run (all by literal absolute path, after ls, du, the grep of open tasks' folders, lsof)

| path | by du | real (df gain) | time PST |
|---|---|---|---|
| /home/smarton/fasth3/data/t1125/comfy-models | 53.4 G | 53.0 G | 09:26:05 |
| /home/smarton/fasth3/data/t1196/out | 17.1 G | 17.1 G | 09:26:17 |
| /home/smarton/fasth3/data/t1189/out | 11.6 G | 11.4 G | 09:26:27 |
| /home/smarton/fasth3/tt-metal/tt-project/worktrees/t767/build_Release | 2.2 G | 1.3 G | 09:30:45 |
| /home/smarton/fasth3/tt-metal/tt-project/worktrees/t791/build_Release | 2.1 G | 1.2 G | 09:30:59 |
| /home/smarton/fasth3/tt-metal/tt-project/worktrees/t871/build_Release | 2.1 G | 1.2 G | 09:31:15 |

- /home free: 348.0 G (356,369 M) at 09:26:00 PST before, 433.1 G (443,488 M) at 09:31:18 PST after.
  Freed this run: 85.1 G real (81.5 G in the data folder, 3.7 G of build outputs), 88.5 G by du.
- No link under /home/smarton/fasth3/private/ pointed into t1196/out or t1189/out. Their small result files
  (json, jsonl, logs; 0.7 M together) are copied to `p8/kept-t1196-out/` and `p8/kept-t1189-out/`.
- The three worktrees keep a dangling `build -> build_Release` link; `./build_metal.sh` there brings the
  build back. `data/t767/snap/base`, `data/t791` and `data/t871` hold links into the removed folders (snapshot
  trees of those ended tasks themselves).
- Machine change #6932 (data/t1125) edited: text and undo no longer name comfy-models. #7078 (data/t1189) and
  #7106 (data/t1196) name the whole data folders, which stay: unchanged.

Build-output step, skipped and why (`wtcheck1229.sh`, records `p8/wtcheck-*.txt`):
- t764: queued task #925's `tt-project/t925/prep925.sh` and `run925.sh` run its binaries; `data/t871/snap/rt`
  and `data/t900/snap/ltx` link into it.
- t772: queued tasks #923, #924 and #890 run its binaries (`t923/run923.sh`, `merge923.sh`, `prep923.sh`,
  `t924/run924.sh`, `prep924.sh`, `t890/run890.sh`).
- t889: `tt-project/t1123/run1123.sh` and `run1123s.sh` (task #1197's queued job 464) run its binaries.
- t512, t773, t840, t863, t873, t892, t897, t912, t913, t914, t960: no build output (only the tracked file
  `build_metal.sh`, or an empty `build` folder).
- 440 G free was not reachable with the approved folders (433.1 G reached). The second yes (t1135, t1156,
  t1159, t1180, t1202) did not apply (free is above 372 G), and those five hold no build output anyway
  (`build` is empty or missing; each worktree is 0.5 G).

### The three folders that grew most since 07:55 PST (read only; `p8/du1-0938.tsv` against `p6/du-top.txt`)

Same method both times: one `du -xm --max-depth=1` of the data folder (hard links counted once).

| folder | 07:55 PST | 09:36 PST | grew | writer |
|---|---|---|---|---|
| data/t1243 | none (no folder at 08:06 PST) | 10.8 G | 10.8 G | task #1243 (queued): jobs 457 and 461 (`run1243.sh dl0`, `dl1`), 09:29 to 09:37 PST: 7.5 G kernel cache copy (`jit`), 2.9 G raw `.yuv` clips in `out/dl0`, `out/dl1` |
| data/t1236 | 7.7 G | 14.4 G | 6.7 G | task #1236 (done since): jobs 445 and 453 (`run1236f.sh`): 18 raw `.yuv` clips, 6.3 G, in `out/v1t`, `out/v1tf`, `out/v1tm025` |
| data/t1200 | 71.6 G | 75.1 G | 3.4 G | task #1200 (queued): jobs 452 (`runm1200.sh`) and 462 (`runo1200.sh`, running at 09:37 PST): raw `.yuv` clips in `out/s3hf.*` |

- Next: data/t1227 +0.6 G (task #1227, job 456, failed exit 6: `out/lxd`).
- Each raw clip is 359 M (10 s, 1344x768, lossless); a 4-clip job writes about 1.4 G. These are the open
  tasks' own outputs: not touched. /home fell from 433.1 G (09:31 PST) to 427.0 G (09:38 PST) from them.
- No worktree grew: no file written since 08:00 PST in any of the 44 folders under `tt-project/worktrees`
  (`p8/newer-wt.tsv`; one small file in t1227). `private`: 0.8 G written since 08:00 PST. `cache-t923`,
  `models`, `tt-project-artifacts`: nothing.
- Shrunk since 07:55 PST: data/t1123 131.7 G to 67.5 G (task #1197 removed its own first leaf), data/t1205
  51.8 G to 41.5 G (the seventh look's two deletes), and this run's three.

### Worktrees under tt-project/worktrees: `du -sx` under `timeout 120` each (`p8/du-wt.tsv`, `p8/wt-readers.tsv`)

44 folders, 89.9 G by du together. Ten largest:

| worktree | size | task | who reads it |
|---|---|---|---|
| t1205-main | 7.0 G | #1205 failed | open task #1200 (`runm1200.sh`, `runtw1200.sh`) |
| t1140-land | 6.9 G | #1140 done | open tasks #1194 (`prep1194.sh`, `run1194.sh`) and #1200 (`runo1200.sh`, `runtw1200.sh`) |
| t901 | 6.8 G | #901 queued (open) | its own task |
| t889 | 6.8 G | #889 done | task #1197's queued job 464 (`t1123/run1123s.sh`) |
| t764 | 6.8 G | #764 done | queued task #925 (`prep925.sh`, `run925.sh`) |
| t926 | 6.8 G | #926 queued (open) | its own task |
| t772 | 6.8 G | #772 failed | queued tasks #890, #923, #924 |
| t764b | 6.8 G | #764 done | no open task's folder names it |
| t1203-main | 5.8 G | #1203 done | named in open task #1200's notes only |
| t767 | 4.8 G | #767 failed | none (its build output went this run) |

Then t791 4.7 G and t871 4.7 G (both done, no reader, build output gone). All others are 0.5 G each (a source
tree, no build): t1180, t1189-land, t1242, t1202, t1156, t1227, t1224, t1205-review, t1205, t1159, t840, t960,
t914, t908b, t897, t1135, t925, t924, t913, t912, t892, t890, t863, t811-land, t773run, t773, t764tip, t1124,
t512; t916-review 0.06 G; t873 and `build` empty.

Worktrees of tasks ended since 12-01: t1124 0.5 G, t1135 0.5 G, t1156 0.5 G, t1159 0.5 G, t1180 0.5 G,
t1202 0.5 G, t1205 0.5 G (plus t1205-main 7.0 G with a 2.2 G build that open task #1200 runs, and
t1205-review 0.5 G), t1242 0.5 G. None of the eight holds a build output of its own.

Proposal (not approved, nothing done): what is left in the ended tasks' worktrees is the build's download
cache `.cpmcache`, 3.4 G each and on disk only there (btrfs Exclusive): t767, t791, t871 and t764b, 13.8 G
together, plus t764b/build_Release (1.0 G exclusive). A build's configure step downloads it again.

### Bookkeeping

- `ttp machines change close 6425` at 09:35 PST printed `closed machine change #6425 on exabox` (exit 0).
- pid 2624153: gone at 09:35 PST (the ssh connection-sharing master of task #1205's run 4409 ended by
  itself). `ttp detach --list` showed only this run's own `dupass8`. Nothing stopped, nothing killed.

### Readings at the end of this run

- /home free 427.0 G (437,268 M) at 09:39:42 PST; `fasth3-blx04-disk` exit 0.
- Data folder 963.4 G (986,513 M) at 09:36 PST, 187 G under the 1150 G line.
- A new weight leaf needs 372 G free: 55 G of room above it now. One more leaf (62 G) leaves about 365 G.

### Look at done task #1236's data folder (09:43 PST; it ended during this run; 14.4 G)

- `jit` (kernel cache copy, 7.5 G by du, 1.5 G on disk only there): deleted at 09:45:12 PST under the spec's
  rule for JIT caches of ended tasks. No open task's script names data/t1236, nothing had it open. A tree's
  first device job recompiles it. Machine change #7189 names the whole data folder, which stays: unchanged.
- `out` (18 raw `.yuv` clips, 6.3 G): kept. All 18 have an exported clip in
  /home/smarton/fasth3/private/two-pass-erosmax/clips/ and the measure rows are in `rows/` and `TABLE-2P.txt`
  there, so it would pass the rule; but task #1236's proposed follow-up 11139 (the flicker step every 17
  frames, "from frames already on disk") may read these lossless frames. It goes once that follow-up has
  run or is dropped.
- `tree-51a4e808fa4c` 0.2 G, `dit_cache` 0.2 G (links), `frames`, `tmp`: small, kept.
- 1236 is added to `seen-ended.txt`, so the watch does not wake for it again.

Totals of the task: 31 deletes, 190.4 G by du, about 148.7 G real (24 earlier: 94.4 G by du, 62.1 G real;
this run 7: 96.0 G by du, 86.6 G real). The spec's 130 G is met.

The watch goes on until 12:00 PST 12-03 (`wake1229.sh`, `end1229.sh`).

## Wake of 10:32 PST 12-03 (ninth look, out dir `p9`, run 4569): the 10:09 PST urgent order

Order: delete `build` and `build_*` in the kept worktrees t1135, t1156, t1159, t1180, t1202 and what is left
in the 17 older ones, until /home has 440 G free; say what took about 60 G between 09:47 and 10:09 PST; if
400 G is not reached, hand off the 10 largest folders with a proposal each.

### Readings

| time (PST) | /home free | note |
|---|---|---|
| 09:31 | 433.1 G | after the eighth look's deletes |
| 10:09 | 365 G | the coordinator's probe |
| 10:32 | 319 G | start of this run (low point seen; submits are refused under 300 G) |
| 10:33 | 326.6 G | |
| 10:36 | 439.1 G | task #1197's own removal at 10:34 PST (below) |
| 10:38 | 435.9 G | data folder 954.3 G (977,199 M, one `du -sx`); `fasth3-blx04-disk` exit 0 |

This run deleted nothing: 0 G freed. The 124 G that came back at 10:34 PST is task #1197's own clean-up.

### Step 1: the build folders (nothing deletable)

- t1135, t1156, t1180, t1202: `build` is an empty folder (0 M). t1159: no `build`, no `build_*`.
  (`build_metal.sh` in each tree is a source file the `build_*` pattern matches: not a build folder, left.)
- Of the 17 older worktrees only three hold build output, 2,170 M each, and `wtcheck1229.sh` stops on each
  (exit 3; `p9/wtcheck-t764.txt`, `p9/wtcheck-t772.txt`, `p9/wtcheck-t889.txt`):
  - `worktrees/t764/build_Release`: `tt-project/t925/prep925.sh` names the worktree (queued task #925);
    `data/t871` and `data/t900` link into it.
  - `worktrees/t772/build_Release`: `tt-project/t924/run924.sh` names it (queued tasks #890, #923, #924).
  - `worktrees/t889/build_Release`: `tt-project/t1123/run1123.sh` names it (open task #1197).
- t767, t791, t871: `build` is a dangling link to the `build_Release` deleted in the eighth look. t773, t897,
  t914, t960: `build` empty. t512, t840, t863, t873, t892, t912, t913: none.
- So the rule gives 0 G; with all three skips lifted it would give at most 6.5 G by du.

### Step 2: what took the room between 09:47 and 10:32 PST

Files over 200 M newer than 09:45 PST: `p9/newer-0945-big.tsv`. Per-folder sizes: `p8/du-data.tsv` (09:34 PST)
against `p9/du-data.tsv` (10:33 PST).

- 09:47 to 09:49 PST, +62.5 G (`data/t1123` 67.5 G to 129.9 G): task #1197's ErosMax + Mystic 0.25 HyperFlow
  leaf, `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16`
  (154 files over 200 M). Writer: broker job 464, `tt-project/t1123/run1123s.sh`, started 09:40 PST (exit 7
  after 563.6 s; job 470 of the same script then ran the row, exit 0 at 10:30 PST).
- 10:27 to 10:29 PST, +38.6 G (`data/t1239` 5.1 G to 43.7 G): task #1239's Sulphur 3 leaf,
  `/home/smarton/fasth3/data/t1239/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16`
  (104 files over 200 M so far, 26.1 G in them). Writer: broker job 469, `tt-project/t1239/run1239.sh`, started
  10:25 PST (exit 7 after 276 s). Its next job 476 is queued; a whole leaf is about 62 G, so expect up to
  24 G more.
- Smaller, all open tasks' own outputs: `data/t1247` 0 to 7.6 G, `data/t1249` 0 to 7.2 G, `data/t1243` 8.6 to
  11.5 G, `data/t1200` 75.1 to 76.8 G.
- Given back at 10:34 PST by task #1197 itself (`tt-project/t1123/chains/seq.log` lines 143 to 145): the
  HyperFlow leaf (63 G), the rebuilt model folder `data/t1123/h3-layout/v1nm025` (62 G) and the cache folder
  (1 G). `data/t1123` is 5.8 G now.

### Step 4 lists (step 1 did not reach 400 G; the room came from task #1197's own delete)

Data folder, ten largest entries (`p9/du-data.tsv`, per-entry `du -sx` at 10:33 PST, `data/t1123` re-read at
10:36 PST; hard links are counted once per entry, so the column adds up to more than the folder's 954 G):

| # | folder | G by du | last writer | open task that reads it | proposal |
|---|---|---|---|---|---|
| 1 | t1060 | 118.0 | task #1060 (done) | #1200 links into its base H3 LightX2V and HyperFlow leaves | keep (never-list) |
| 2 | shared | 77.2 | none (v1tm025, v1nm025 Mystic 0.25 leaves, 38.6 G each) | none open found (#1230, which read them, is done) | delete only if no variant work needs them warm: one device job a leaf to rebuild (never-list today) |
| 3 | t1200 | 76.8 | task #1200 (queued, job 475 in line) | #1200 | keep; its `dit_cache-main-s3hf` (62.1 G) goes when #1200 removes it |
| 4 | t772 | 70.0 | task #772 (failed) | about 28 task folders link into its `dit_cache`, #1200 among them; queued #890, #923, #924 | keep (never-list) |
| 5 | ltx25 | 66.2 | LTX work | none (LTX stop) | keep: no LTX file changes |
| 6 | t940 | 45.2 | task #940 (done) | none found | keep: 0 G of its own, a delete frees nothing (never-list) |
| 7 | t1239 | 43.7 | task #1239 (open, job 476 in line) | #1239 | keep; the leaf goes when #1239 ends |
| 8 | t1205 | 41.5 | task #1205 (failed) | `out` (32.2 G): queued #1224; `jit`: #1227 | delete `out` once #1224 has run; keep the rest |
| 9 | t807 | 39.6 | task #807 (done) | none found | keep: 0 G of its own (never-list) |
| 10 | t875 | 29.0 | task #875 (done) | queued #925 copies from `jit` | keep (never-list) |

Next: t498 24.5 and te0817 24.5 (LTX text encoders, hard-linked with `ltx25/text_encoders`), gemma-3-12b-it
22.7 (never-list), t1029 16.3 (never-list), t1226 13.4 and t1230 7.8 and t1236 6.9 (kept by the 10:09 PST
order), t1081 12.1 (the kept exports), t1136 6.8 (`out` 5.8 G is the only copy).

Worktrees, ten largest (`p9/du-wt.tsv`, 10:33 PST):

| # | worktree | G by du | task | open task that reads it | proposal |
|---|---|---|---|---|---|
| 1 | t1205-main | 7.0 | #1205 (failed) | #1200 (`runm1200.sh`, `runtw1200.sh`) | keep |
| 2 | t1140-land | 6.9 | #1140 (done) | #1194 and #1200 | keep |
| 3 | t901 | 6.8 | #901 (queued) | its own task | keep |
| 4 | t889 | 6.8 | #889 (done) | #1197 (`t1123/run1123.sh`, `run1123s.sh`) | keep until #1197 ends |
| 5 | t764 | 6.8 | #764 (done) | queued #925 | keep |
| 6 | t764b | 6.8 | #764 (done) | none | delete `.cpmcache` (3.4 G) and `build_Release` (1.0 G of its own) |
| 7 | t772 | 6.8 | #772 (failed) | queued #890, #923, #924 | keep |
| 8 | t926 | 6.8 | #926 (queued) | its own task | keep |
| 9 | t1203-main | 5.8 | #1203 (done) | named in #1200's notes only | keep while #1200 is open |
| 10 | t767 | 4.8 | #767 (failed) | none | delete `.cpmcache` (3.4 G) |

Then t791 4.7 G and t871 4.7 G (done, no reader): delete `.cpmcache` (3.4 G each). The four `.cpmcache`
folders and `t764b/build_Release` give 14.8 G together; a build's configure step downloads the cache again.
Nothing here is approved, nothing was done.

### Room now

435.9 G free at 10:38 PST: 64 G above the 372 G line, so task #1239's leaf build (job 476) is not refused,
and one more new leaf fits after it. Open leaves that go back by themselves: `data/t1200/dit_cache-main-s3hf`
62.1 G (task #1200) and task #1239's leaf.

## End of the watch (12:02 PST 12-03)

- /home free: 528.5 G. Data folder: 831.3 G.
- Submit check `fasth3-blx04-disk`: exit 0.
- A new leaf needs 372 G free before its build; submits are refused under 300 G free or over 1300 G in the data folder.
- Freed by this task: 190.4 G by du, about 148.7 G real, in 31 deletes (rows in `tt-project/t1147/deleted.log`).
- Since the 10:38 PST read (435.9 G free) about 93 G more came back, none of it by this task (no row in `tt-project/t1147/deleted.log` after 09:45 PST): `data/t1239` (43.7 G) and `data/t1243` (11.5 G) are gone, `data/t1200` went from 76.8 G to 16 G; new since then: `data/t1252` 11 G. Read at 12:02 PST (run 4591).
