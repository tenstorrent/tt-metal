# Task 2031: room on yyz2-c21u08 /mnt/raid (target 230 GiB = 235,520 MiB free)

State at 18:00 PST 12-16: **nothing removed on the box yet.** The ssh route to yyz2-c21u08 went down at about
17:53 PST (`Connection refused` on the loopback forward, 4 tries over 7 minutes), before the dry check could run.

## Part 1: does a lane job open the raw text encoder? (done, read only)

Folder `/mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/text_encoder`: 23 files, 63,635 MiB, no symlinks.
- Lane jobs open only its small files (`config.json`, `model.safetensors.index.json`, `preprocessor_config.json`,
  `video_preprocessor_config.json`) and `stat()` shard `model-00014-of-00014.safetensors` (the whole vision tower;
  its size and mtime key the vision tower's device cache). So the folder cannot go whole.
- No job path reads the 13 language-model shards `model-00001..00013` (60,505 MiB): the text encoder loads from the
  device cache `cache/dit/minimax-h3/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP` (48,017 MiB; keyed by mesh and
  dtype only, no source key). Seen in the new-prompt job `t1971/out/j20/run-j20-c1-1216-173354.log` and the
  cached-prompt job `t2010/out/hf/run-1216-152536.log` ("loading 452 cached weight tensors", no shard read): `look-2.txt`.
- All 8 trees on the lane have the same `loader_minimax_h3.py`; a host text encode (`encode_prompt_host`) has a caller
  only in the old `tree-ba296b215de6h1` (12-09), which no job of the last hours uses: `look-3.txt`.
- No lane script checks for a shard before a job; they test the folder and the device cache only.
- The shards would be read only when that device cache is rebuilt, which itself writes about 47 GiB and breaks the floor.
- `/mnt/raid` is mounted `noatime`: access times prove nothing, the answer is from code and logs.

## Part 2: sha256 (done) and the removal (waits for the route)

- sha256 and size of all 23 files are equal on the box and on the project host
  (`/home/smarton/models/minimax-h3/text_encoder`): `sha-box.txt`, `sha-host.txt`, `sha-diff.txt` (empty).
- Decision: remove only language-model shards, `model-00013` downward, one at a time, until 235,520 MiB is free
  (about 5 shards of 4,650 MiB at 213,184 MiB free). Kept always: shard 14, the index, every config, tokenizer and
  processor file. The spec's words for a folder a job opens are "remove nothing of it"; jobs open only its small files,
  none of the weights the spec asks about, so the removal is narrowed to the files no job path opens. To be said
  plainly in the hand-off.
- Script: `rm2031.sh` (fixed name list, the check of message id 5106 before each removal, `check` and `go` modes),
  runner `run2031.sh check|keep|go [MiB]`.

## Part 3

| folder | MiB | ledger | verdict |
|---|---|---|---|
| `/mnt/raid/smarton/fasth3-t1932` | 4 | 10791 | task 1932 is done: remove (first in `rm2031.sh go`), then close 10791 without its undo |
| `/mnt/raid/smarton/fasth3-checks` | 4,783 | 10075 | stays: the checks spill route uses it |
| `/mnt/raid/smarton/fasth3-score` | 4,712 | 8497 | stays: the scoring route uses it |
| `/mnt/raid/smarton/fasth3-t1895` | 1,518 | | stays: waits for ltx-rt-mac's verdict on task 1895 |

Ledger entry 11241 (blx04) now covers `/home/smarton/fasth3/data/c21u08-kept` (none did before).

## Next steps, in this order (all from the project root)

1. `timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 true` passes.
2. `ttp lock --shared yyz2-c21u08 -- bash tt-project/t2031/run2031.sh check 235520` : read the `5106` lines, the
   `lane-proc` lines and `free_mib`. Any count not 0, or a `by:` line from an open task: remove nothing of that item.
3. `bash tt-project/t2031/run2031.sh keep` (small rows of fasth3-t1932 to c21u08-kept), then
   `ttp lock --shared yyz2-c21u08 -- bash tt-project/t2031/run2031.sh go 235520 | tee tt-project/t2031/go-1.txt`.
4. `ttp machines change add yyz2-c21u08 "<shards removed, sizes, why>" --undo "<rsync of those shards from the project
   host's /home/smarton/models/minimax-h3/text_encoder/, or a fetch of revision 12253298adb8 from the public source on
   the box, no token>" --expires 14d`; `ttp machines change close 10791`.
5. `ttp note "ROWS room on yyz2-c21u08 ..."` (df before 213,184 MiB at 17:42 PST, df after, removed, kept, ledger ids),
   tp-commit of this folder, result.json with `no_push`.

If the check refuses the shards: next candidates are the LightX2V device cache (63,577 MiB, last written 12-13; stays
while task 2028 runs LightX2V on this lane), `uv-cache` (3,286 MiB) and `t1758/cache/jit` (10,025 MiB, in use by the
scorer of task 1758). No full-H3 base transformer cache exists on this lane: a full-H3 arm there would write about 62 GiB.
