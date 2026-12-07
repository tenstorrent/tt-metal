# Task 1412 state (old Eros card reference on CPU)

Times PST. Rule: /home/smarton/fasth3/private/blur-olderos/cardref/RULE-CARDREF-OLDEROS.txt
(sha256 8eb5c5f72f6292d93b75df81de33891bbc6ea52701a449156cdc21156d65b5ce; first 6616 bytes written 10:03 12-06,
sha256 8b3482cc...; two dated additions, both before any frame existed).

- plan: done (note `ROWS olderos-cardref plan`, 12-06).
- rule-first: done (notes `ROWS olderos-cardref rule` and `rule addition`).
- render: first start 10:12 12-06 FAILED at the model load at 10:17 (chain rc 1, nothing sampled): the old Eros
  file stacks 32 output heads per stream (PDD head bank) and its config metadata has no pdd_steps, so ComfyUI
  89f6f3d5 built one head and load_state_dict raised a size mismatch. Fixed in ref1412.py only (declare_heads:
  pdd_steps 32 from the file's own source_inference_contract, handed to ComfyUI's own loader; log_heads logs the
  heads each forward uses). Rule addition 2 and note `ROWS olderos-cardref rule addition 2` say so.
  RESTARTED 10:25 12-06 as `refchain1412b` (same script refchain1412.sh), detached under run 5097,
  rc file tt-project/state/runs/5097/refchain1412b.rc. Output /home/smarton/fasth3/data/t1412/ref/ex4-s44-f39-card-olderos
  (run.log, pieces.log, done.json at the end; STOP-20H.txt if the first forward projects past 20 h).
- script check: done 10:14 12-06, before the card clip exists: Console seed 44 = 2.450 / 2.134 (record 2.45 / 2.13).
  Rows of this run at frames 8 / 24: served sv 1.14 / 1.54, b41 1.04 / 1.57, f24 0.96 / 1.37, e8 1.39 / 1.72.
- render: DONE. Chain refchain1412b rc 0, 39 frames, 10:25 to 16:59 12-06 (7.4 h wall, 4 threads): pass 1 forwards
  845-1207 s each, pass 2 forwards 3906 / 3978 / 4227 s, VAE decode 3146 s.
- rows: done 17:02 12-06 (`post1412.sh` rc 0). Frames 8 / 24, BOX=100,330,320,240 MARGIN=16:
  card raw 1.00 / 1.52, card lossless 0.94 / 1.47, served sv 1.14 / 1.54, b41 1.04 / 1.57, f24 0.96 / 1.37,
  e8 1.39 / 1.72, Console 2.45 / 2.13, the line 2.09 / 2.15. Brightness against the start picture at frames 0 / 8 / 24:
  card window -0.2 / -2.0 / -2.4, whole -0.7 / -0.6 / -2.0; served window -3.9 / -4.7 / -4.4.
- crops: done (an AI look). The window holds the head at frames 8 and 24 in every clip. Card fur smooth like served,
  b41 and f24; Console alone shows separate strands (half of Console's window is chest fur).
  Whole-frame sheet sheet-card-whole.jpg (sheet1412.py): a sound render.
- verdict: (B) the model's own. Card raw is within 0.3 at both frames of b41 (0.04 / 0.05 apart) and of f24
  (0.04 / 0.15 apart). (A) not met. Notes `ROWS olderos-cardref` and `ROWS olderos-cardref files`, 17:05 12-06.
- hand-off: done in run 5105 (result.json with `message` for the chat). Nothing is left to run.

Verdict windows of this run (frames 8 / 24, raw export of the card clip decides):
- (A) >= 2.09 and >= 2.15 (the line), or >= 2.15 and >= 1.83 (Console's 2.45 / 2.13 less 0.3).
- (B) within 0.3 of b41 (0.74-1.34 and 1.27-1.87) or of f24 (0.66-1.26 and 1.07-1.67), at both frames.
- (C) anything else.
