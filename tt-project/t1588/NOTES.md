# t1588: device lane on yyz2-d30u08 (bh-glx-803-d30u08)

Rules of this box (borrowed, Quad's): no reset, no power-cycle, no chip write, no sudo; only
/mnt/raid/smarton/fasth3-d30u08; device jobs only as `ttp lock yyz2-d30u08 -- <cmd>` (one lock for
Quad and us), 600 s at most each; builds and copies at nice 19; a chip that does not read: stop, note to Quad.

## Done
- 00:14 EST 12-09 state read: 32 chips on PCI, no holder of /dev/tenstorrent, 566 G RAM, /mnt/raid 21T free,
  lock free, occupancy free. Tools on the box: /usr/local/bin/uv, python3.10, rsync, git.
- Folder /mnt/raid/smarton/fasth3-d30u08 made (in bin models cache/{jit,dit/minimax-h3} tmp home out jobs),
  change ledger entry 8450 (its undo removes that folder; ends 2026-12-15). Never run that undo from a task:
  the hook treats it as the user's.

## Plan (step 2)
- No build on the box: copy blx04's build /home/smarton/fasth3/data/builds/f1d42f712847 (its ttnn and
  tt_metal equal the tip ba296b215de6: `git -C $B0 diff --quiet ba296b215de6 -- ttnn tt_metal`), without
  .git .cpmcache models tests docs tech_reports tt-train, build_Release only lib -> $T/build-f1d42f712847.
- Python tree of the tip: git archive ba296b215de6 models tests tt_py_test_utils_common conftest.py pytest.ini
  -> $T/tree-ba296b215de6 (+ COMMIT).
- venv on the box: uv venv --python /usr/bin/python3.10; uv pip install --no-deps -r t1452/req1452.txt
  (CPU torch index); import check t1452/imp1452.py with TT_VISIBLE_DEVICES= expecting IMPORT_OK.
- Weights from blx04 (sha256 lists there): flash/fl2va_bf16 26 G (SHA256SUMS.fl2va_bf16), then
  ~/models/minimax-h3 {text_encoder 63 G, vae 9.8 G, audio_vae, processor, tokenizer, schedulers, index files,
  transformer 62 G}, ~/models/lightx2v-h3-turbo/{minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16 1.3 G,
  minimax_h3_hyperflow_8step_v1.0 2.7 G}.
- dit cache leaves from /home/smarton/fasth3/data/t1444/dit_cache/minimax-h3 (rsync -L, three are symlinks to
  sulphur's): flash leaf 36 G, text_encoder 47 G, vae_decoder 4.6 G, audio_decoder 0.5 G, vae_encoder 0.2 G,
  then hyperflow 63 G and lightx2v 63 G leaves.
- Proof clip: driver t1526/drive_flash1526.py, cases t1526/cases1526.json, frames t1444/frames/ex4-{first,last}.png,
  env of t1574/run1574.sh label flashon*, plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44.
- blx04 twin: /home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json
  (job 343, tree 14036f3c9c2f): latent_sha256 9e4ba95f7a2ecf18..., frames_sha256 0b9816e082610250...,
  noise video 66c38c4a09d8..., audio 71125d391cae.... No blx04 Flash clip on ba296b215de6 itself.

## Next step
Write stage1588.sh (blx04 side), send the small stage and the build files (read the transfer rate), then
the Flash-first copy chain detached; venv + import check on the box; job script; proof clip under the lock.
