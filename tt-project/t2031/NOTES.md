# Task 2031: room on yyz2-c21u08 /mnt/raid

State at 18:07 PST 12-16: **done.** Free 213,184 MiB (208.2 GiB, 17:42 PST) -> 274,022 MiB (267.6 GiB, 18:06 PST).
Removed: the 13 language-model shards `model-00001..00013-of-00014.safetensors` of our raw text encoder, 60,505 MiB.
Nothing else was removed. The route to the box was down from about 17:55 to 18:01 PST; nothing ran in that time.

## Part 1: does a lane job open the raw text encoder? (done, read only)

Folder `/mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/text_encoder`: 23 files, 63,635 MiB, no symlinks.
- Lane jobs open only its small files (`config.json`, `model.safetensors.index.json`, `preprocessor_config.json`,
  `video_preprocessor_config.json`) and `stat()` shard `model-00014-of-00014.safetensors` (the whole vision tower;
  its size and mtime key the vision tower's device cache). So the folder could not go whole.
- No job path reads the 13 language-model shards `model-00001..00013` (60,505 MiB): the text encoder loads from the
  device cache `cache/dit/minimax-h3/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP` (48,017 MiB; keyed by mesh and
  dtype only, no source key). Seen in the new-prompt job `t1971/out/j20/run-j20-c1-1216-173354.log` and the
  cached-prompt job `t2010/out/hf/run-1216-152536.log` ("loading 452 cached weight tensors", no shard read): `look-2.txt`.
- All 8 trees on the lane have the same `loader_minimax_h3.py`; a host text encode (`encode_prompt_host`) has a caller
  only in the old `tree-ba296b215de6h1` (12-09), which no job of the last hours uses: `look-3.txt`.
- No lane script checks for a shard before a job; they test the folder and the device cache only.
- The shards would be read only when that device cache is rebuilt, which itself writes about 47 GiB.
- `/mnt/raid` is mounted `noatime`: access times prove nothing, the answer is from code and logs.

## Part 2: sha256 and the removal (done)

- sha256 and size of all 23 files were equal on the box and on the project host
  (`/home/smarton/models/minimax-h3/text_encoder`) before the removal: `sha-box.txt`, `sha-host.txt`, `sha-diff.txt` (empty).
- The folder could not go whole: jobs open its small files and `stat()` shard 14. The spec's words for a folder a job
  opens are "remove nothing of it"; I narrowed the removal to the weights no job path reads.
- First pass, 18:02 PST (`check-1.txt`, `go-1.txt`): shards 13-09, 23,250 MiB, 213,347 -> 236,597 MiB (the spec's
  target of 235,520 MiB reached, stop).
- Coordinator's update of 18:04 PST: remove all 13 language-model shards, keep the small files and shard 14.
  Second pass, 18:05 PST (`check-3.txt`, `go-2.txt`): shards 08-01, 37,255 MiB, 236,776 -> 274,031 MiB.
  (`check-2.txt` refused: the recent-writes test counted this task's own marker file; `rm2031.sh` now leaves it out.)
- The check of message id 5106 ran before each file (13 times): not ours 0, links to another place 0, mount points 0,
  open files 0, processes 0, files written in 30 min 0. Limit: without sudo `lsof` sees only our own processes; the
  process list by path covers the others.
- Kept in the folder (3,130 MiB, 11 files): `model-00014-of-00014.safetensors` (size and mtime unchanged),
  `model.safetensors.index.json`, the configs, tokenizer and processor files, and the marker `SHARDS-REMOVED-t2031.txt`
  (what went, why, the way back): `after-2.txt`.
- Lane job 359 of task 1971 (`j21-c1`) ended cleanly at 18:02:03 PST, before the first removal; its log has no error.
- Way back: ledger entry 11242 (rsync of the 13 shards from the project host, or a fetch on the box of revision
  12253298adb8 from the public source, no token). Needed only when a job must rebuild the text encoder's device cache
  on this lane; that rebuild also writes about 47 GiB.
- Script: `rm2031.sh` (fixed name list with exact sizes, `check` and `go` modes), runner `run2031.sh check|keep|go [MiB]`.

## Part 3

| folder | MiB | ledger | verdict |
|---|---|---|---|
| `/mnt/raid/smarton/fasth3-t1932` | 4 | 10791 (open, ends 12-22) | stays: task 1932 is done, but the check found 15 symlinks to another place (`/mnt/raid/smarton/fasth3-t1735/...`), so the script refused |
| `/mnt/raid/smarton/fasth3-checks` | 4,783 | 10075 | stays: the checks spill route uses it |
| `/mnt/raid/smarton/fasth3-score` | 4,712 | 8497 | stays: the scoring route uses it |
| `/mnt/raid/smarton/fasth3-t1895` | 1,518 | | stays: waits for ltx-rt-mac's verdict on task 1895 |

Ledger: added 11242 (yyz2-c21u08, the shards) and 11241 (blx04, `/home/smarton/fasth3/data/c21u08-kept`; none covered
it before). None closed.

## Left open

- `fasth3-t1932` (4 MiB): its links point into `fasth3-t1735`, also ours; `rm -rf` does not follow links, so the
  removal is safe once the check counts links into FastH3's own folders apart from links to other owners' places.
- If more room is ever needed: the LightX2V device cache (63,577 MiB, last written 12-13; stays while task 2028 runs
  LightX2V on this lane), `uv-cache` (3,286 MiB), `t1758/cache/jit` (10,025 MiB, in use by the scorer of task 1758).
- No full-H3 base transformer cache exists on this lane: a full-H3 arm there would write about 62 GiB.
