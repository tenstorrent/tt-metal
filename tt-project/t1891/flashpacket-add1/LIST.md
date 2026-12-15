# Addendum 1 to the Flash packet `flashpacket-20261214` (FastH3 task 1891)

Written 2026-12-14 17:55 PST. It answers the list in ltx-rt-mac's note 81eb5034863063a5 (17:36 PST) item by item,
from files that were already saved. No device job, no render, no rerun; nothing was re-made. What was never saved
is named as missing.

Base packet (unchanged, read-only): `/home/smarton/fasth3/data/t1891/flashpacket-20261214/` on g15blx04, 119 files.
sha256 of its `MANIFEST.sha256`: 3a7a62af2341d6eb406372c0e014188e7af674127e18e004d7f76dedb35d9762.
This folder: `/home/smarton/fasth3/data/t1891/flashpacket-20261214-add1/`; its own `MANIFEST.sha256` lists every file here.

## The list, item by item

| asked | where | state |
|---|---|---|
| fA/dump-boff, fB/dump-off, fC/dump-on arrays with meta.json and source.txt, full SHA-256 manifests | base `arrays/fA-dump-boff`, `arrays/fB-dump-off`, `arrays/fC-dump-on` (26 .npy + meta.json + source.txt each); base `MANIFEST.sha256` (every file); base `checks/box-sha256.txt` (hashes taken on the box before the copy), `checks/array-verify.tsv` | present |
| jobs 367/378/380 identity, pipeline, dump and terminal rows | base `jobs/fA`, `jobs/fB`, `jobs/fC`: `rows.jsonl` (whole files, byte-equal to the box) and `rc`; `jobs/status-367.txt`, `status-378.txt`, `status-380.txt` (the broker's receipts); `identity/fA.json`, `fB.json`, `fC.json` | present |
| consumed inputs | base `identity/<tag>.json` field `inputs` (sha256 of first.png, last.png, prompt.txt, voice.wav); meta.json `plain` fields `in.rate`, `in.prompt_sha256`, `in.seed` | hashes present; the input files themselves are left out on purpose (no prompt text, no wav) |
| actual padding policy | base identity field `pipeline.voice_pad_to_max` = false (all three arms); meta.json `valid_T` = 255; base README section "Valid / padding coverage recorded by the dumps" | present |
| loaded Python, library, build | base `arrays/*/source.txt` (180 loaded files with sha256: 108 from the tree, 72 from the build dir); identity fields `tree.*`, `build.libs` (6 libraries, sha256 each), `build.libs_other`, `kmd`; `checks/overlay-fA.tsv`, `overlay-fB.tsv`, `overlay-fC.tsv` | present, except: the 380 other build libraries have one hash over names, sizes and mtimes, no content hash per file (never saved) |
| weights identities | base identity fields `weights.*` (manifest sha256, 53 files, 98.0 GiB, `changed_since` empty, the 9 Flash files with sha256 each), `flash_sums` (8 of 8 checked), `flash_dir` | present |
| cache-content identities | base identity field `caches.*`: per cache folder the file count and one hash | partly: that hash is over file names, sizes and mtimes, not over file content (a content hash of the tensor caches was never saved); the kernel (JIT) cache has no identity at all (never saved) |
| finite counts | base `checks/finite.tsv`: 419,901,461 values a folder, 0 nan, 0 inf | present |
| valid/padding coverage | base meta.json `valid_T` = 255 and `voice_pad_to_max` = false | partly: no per-array valid length or padding mask was saved (meta.json has sha256, shape, dtype and src per array only) |
| per-clip repeated-serving receipts | base `jobs/p1r2/rows.jsonl` (broker job 382, 18 clip rows), `jobs/p1r3/rows.jsonl` (broker job 391, 18 clip rows), `jobs/status-382.txt`, `status-391.txt` | present; these rows carry no identity row: their tree is named only in the receipt's command line |
| 8192-byte regression receipts | this folder, see below | present for the device jobs; no saved receipt of the unit test |
| execution-bound bridge through the published head and job 391 | base `checks/bridge.txt`, `checks/overlay-*.tsv`, `checks/job-facts.json`, `identity/p1r3.json` (an empty list) | present with these limits: fB and fC loaded 4 files with c1386094baad's content; against 5b8e5dee0004 two loaded files differ; job 391 saved no loaded-source list and no identity row, so its head is bound only by the receipt's command line (`tree-5b8e5dee0004`); no Flash arm ran on 5b8e5dee0004 |

## What this folder adds: the 8192-byte regression receipts

All are LightX2V (h3-fast-r2v) jobs on yyz2-d30u08 through its broker, 4x8 mesh, split on by `MINIMAX_H3_AUDIO_T_SHARD=1`
unless said. None is a Flash job.

| tag | broker job | tree (from the receipt's command line) | device set (row `pipeline`, field `mesh_params`) | result | files |
|---|---|---|---|---|---|
| g4 | 224 | c1386094baad (before the fix) | `serving`: 4352 B payload | rc `6 441`; row `hang` at clip 3: TT_THROW TIMEOUT | `jobs/g4/rows.jsonl`, `jobs/g4/rc`, `jobs/status-224.txt` |
| g5 | 231 | c1386094baad | `serving`: 4352 B | rc `6 316`; row `hang` at clip 3 | `jobs/g5/...`, `jobs/status-231.txt` |
| g6 | 238 | c1386094baad | `serving`: 4352 B | rc `6 350`; row `hang` at clip 3 | `jobs/g6/...`, `jobs/status-238.txt` |
| g7 | 251 | c1386094baad | `serving8k`: the same set with an 8192 B payload | rc `0 470`; 18 clip rows, 13 with a new voice, no hang | `jobs/g7/...`, `jobs/status-251.txt` |
| s1 | 398 | 5b8e5dee0004 (the published head) | ring set, 4352 B | arm `lazy` (split off) and arm `lazys` (split on): one clip each, the same hashes (frames cb3e5994dbb07653, sound 6de36759eb4e705f); arm `first`: no clip, the broker ended the job at 661 s during a cold kernel compile (rc `6 661`, receipt: preempted, exit 143) | `jobs/s1/rows.jsonl`, `jobs/s1/rc`, `jobs/status-398.txt` |

Notes on these files:
- `jobs/s1/rows.jsonl` is the whole file from the box. Its 20 rows with arm `off` are from an earlier job that used the
  same tag, not from job 398. Job 398's rows are the 8 rows with arm `lazy`, `lazys` and `first`.
- None of these rows has an identity row (g4-g7 ran an older driver; s1's driver writes none). Tree and build are
  named only in each receipt's command line. The payload size is the driver's device set name, not a value read
  back from the device (the Flash arms' identity rows do carry the read-back 4352).
- `checks/box-sha256.txt`: sha256 of each rows.jsonl and rc taken on the box before the copy.

## Never saved (named, not re-made)

- A receipt of the unit test `models/tt_dit/tests/unit/test_audio_halo_row_split.py` on 5b8e5dee0004: the landing's
  check run (965 passed, 3 skipped) does not list this file and no log of its own run was kept.
- Loaded-source lists, library, weights and cache identities for jobs 382, 391, 224, 231, 238, 251 and 398.
- Content hashes of the tensor caches and any identity of the kernel cache.
- Per-array valid lengths or padding masks of the dumps.
- Job logs, run logs and stack files are on the box and were left out of both folders.

## Not in either folder

No credentials, no tokens, no prompt text, no wav, no weights. Paths in the rows are FastH3's own folders on
yyz2-d30u08 (`/mnt/raid/smarton/...`); no path of the serving project.
