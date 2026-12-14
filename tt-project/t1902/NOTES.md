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
