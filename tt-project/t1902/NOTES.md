# Task 1902: voice encode at 60800 samples, first differing encoder layer (no_push)

State 09:20 PST 12-14 (run 7426):
- done: note-first (note 2fea4ef451ba3c87 to ltx-rt-mac); hand-over paragraph correction (commit 7bae430c3c6f,
  reply 33a9b46fd5139530 to 5f603c029aa8d450: it promises a word when the job is sent).
- design: hooks on the loaded encoder module (no forward of our own): wrap the module globals `_zero_tail`
  (pre-mask and post-mask) and `_snake_row_major`, instance `forward` wrappers on trunk convs, encoder blocks,
  residual units and their inner convs, the strided conv, pre_block parts, mean_proj, logs_proj; patch
  `ttnn.transformer.scaled_dot_product_attention` for q/k/v and its output. Per stereo shard read after each op.
- job: ONE broker job on yyz2-d30u08, F=1 (`MINIMAX_H3_AUDIO_T_SHARD=0`), tree-0ef5cfaa8ead, build-a29b7b89691c,
  through `templates/broker-box/send.sh run yyz2-d30u08 1902 loc1 570 ...` under `ttp detach`. Not sent yet.
- box: lane /mnt/raid/smarton/fasth3-d30u08; job folder t1902/ (to stage); device cache
  cache/dit/minimax-h3/audio_encoder_split-weight_wp3; weights models/minimax-h3/audio_vae.
- inputs: saved case randn60800 of /home/smarton/fasth3/data/t1886/edge/edge0a/par.pt (x, a_mean, a_logs, b_mean, b_logs).

Next step: write drive1902.py and box/flash1902.sh here, stage, ledger entry, send the one job, tell ltx-rt-mac.
After the job: fetch rows to /home/smarton/fasth3/data/t1902/, CPU run of the first differing layer (authors'
module) to say which shape moved, replies to cfc436bdf20ece2b, `ROWS voice encode first layer:` note, result.json.

## 09:35 PST: driver written

- `tt-project/t1902/drive1902.py` (test `test_t1902loc`) is written and compiles. Not yet staged on the box.
  Rows go to `<out>/loc.jsonl`: prov (before the device opens), input, load, plain A1/B1 (against task 1892's saved
  bytes), cap per tap, hooked, cmp per tap, first, tensor (sha256 per saved tensor), prov_end. Tensors under `<out>/t/<arm>/`.
  Env beyond drive1886par.py: `T1902_IN` (saved case file), `T1902_SUMS` (tree sums file), `MINIMAX_H3_AUDIO_T_SHARD=0`.
- Next: write `tt-project/t1902/box/flash1902.sh` (copy of the guard/run part of `tt-project/t1886/flash1886.sh`,
  Q=$T/t1902, tree-0ef5cfaa8ead, `-k test_t1902loc`), build `in/randn60800.pt` from
  `/home/smarton/fasth3/data/t1886/edge/edge0a/par.pt`, stage on the box under `/mnt/raid/smarton/fasth3-d30u08/t1902/`
  (bin/ with drive1902.py, drive1842.py and vae_audio_mod.py copied from `../t1886/bin/`, job.env, cwd/, home/, out/, in/),
  ledger entry, then ONE job: `send.sh run yyz2-d30u08 1902 loc1 570 ...` under `ttp detach t1902-job`. Tell ltx-rt-mac when sent.
- The job is NOT sent yet.

## 09:23 PST: launcher written, staged, import check passed; job NOT sent yet

- `box/flash1902.sh` (launcher, exit 0 done / 6 failed / 7 stopped / 75 nothing opened) and `box/dry1902.sh` (CPU-only
  `pytest --collect-only`, devices hidden) written. Driver has the lineage patch.
- Staged on yyz2-d30u08 in `/mnt/raid/smarton/fasth3-d30u08/t1902/` (`bin/drive1902.py` b71c6d48, `bin/drive1842.py`
  873c0df3, `bin/vae_audio_mod.py` 0a32808a, `bin/flash1902.sh` d7044edf, `in/randn60800.pt` b336dded, `job.env`,
  `flash1902.sha256` over those five). Change ledger entry #10507 (undo: rm -rf of that folder).
  If a staged file is edited: copy it again and regenerate `flash1902.sha256`.
- Import check on the box (no device): 1 test collected in 2.8 s, the provenance row is written before the device
  opens (`out/dry/loc.jsonl`): native libs with sha256 (_ttnn.so 89cf6c99, _ttnncpp.so cfa142c5, libtt_metal.so
  bbe81fce, libtt-umd, libtt_stl, libtracy), modules from tree-0ef5cfaa8ead, weights safetensors 52c59e67 (605429340
  bytes), config 9a3c645f, encoder cache digest 5f56e40c over 175 files; the cache folder records no source weights
  (`cache_dict.json` is `{"format": 1}`), so lineage is the driver's bias comparison at the job's end.
- Next: read the broker queue (`ssh yyz2-d30u08 tt-device-mcp status | head`); when short and no job of tasks
  1891/1896/1899 waits, send ONE job:
  `ttp detach t1902-job --idle-ok "waits on the yyz2-d30u08 broker" --step none -- tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1902 loc1 570 "<what>" -- bash /mnt/raid/smarton/fasth3-d30u08/t1902/bin/flash1902.sh loc1`
  then tell ltx-rt-mac it is sent (`ttp note --reply cfc436bdf20ece2b`). After it: fetch `out/loc1/loc.jsonl`, the run
  log and the needed tensors to `/home/smarton/fasth3/data/t1902/`, name the first differing layer, CPU check of that
  layer, rows to ltx-rt-mac, `ROWS voice encode first layer:` note, result.json.
