# The fault a user would see in this cell, from records only (read 02:42 EST 2026-12-10; nothing rendered)

Cell: base H3 + LightX2V, references + first + last (arm lxr-fl), ex4 request of task 1542, seed 44, 243 frames, 1344x768.

- Device clip on record: `/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv` (export `t1524/export/lxr-fl.mp4`), task 1524,
  blx04 broker job 194, tree bb3645e89ac9. Tasks 1663 and 1678 kept forward tensors only, no clip.
- Reference clip: `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/` (authors' code on CPU, fp32, seed 44, same start noise,
  4 forwards, yyz2-c21u08, task 1542). A hybrid: the authors' pipeline has no such mode, so their code ran with our
  picture-row layout (t1542/NOTES.md:12-26).
- Sulphur's served ex4 clip (`/home/smarton/chat-run/rfl/ex4-h3-lightx2v-rfl2v-s44.mp4`) matched arm lxr-rfl (with the
  sheet), not lxr-fl (t1524/NOTES.md:124). So no served clip of exactly this cell is on record; the device clip above is.
- What is seen (t1659/NOTES.md:229-231): "What is visible: content, not an artifact. Ours pushes in to a close two-shot
  ... No tearing, grid, colour error or smear seen in frames 8, 24, 47, 120." "No blur seen in the crops" (:222).
  "Flicker: none by measure" (:225). The look was the task's agent on a 4-frame sheet (whole frame and a 1:1 centre crop).
- Measures: ours moves 3.2 times as much (frame difference 5.41 against 1.71, t1659/NOTES.md:226-227); pushes in to a
  close two-shot at frames 47 and 120, back wide by 200, the reference stays wide (PSNR to the nearer picture 10.71 / 10.90 dB
  against 13.81 / 13.84 dB, t1542/NOTES.md:325-328); 2-4.5 grey levels darker at frames 4-24 (frame 8: 112.4 against 115.7;
  frame 24: 87.0 against 90.9) and 4.5-5.5 brighter at frames 47-144 (frame 120: 87.3 against 82.5) (t1659/NOTES.md:223-224);
  sharpness 102-104% of the reference at frames 0-24 and 200-242, 87-95% at 47-144 (t1659/NOTES.md:221-222).
  Both clips darken under the first picture (ours -3.63/-14.53/-40.15/-41.26 at frames 0/8/24/120, authors'
  -2.93/-11.19/-36.26/-44.78, t1542/NOTES.md:312-314): the recipe's own.
- TT Console's LightX2V on the same request: none on record. The only Console LightX2V clips on record are
  `/home/smarton/chat-run/cb/b4/ttc-s42/43/44.mp4`: the hedgehog prompt with a start picture, no references
  (t1427/NOTES.md:127-129). Not known how Console renders this request.
- Plainly: a visible artifact (flash, blur, tearing, flicker, colour error) is NOT on record for this cell. What is on
  record is different content (more camera motion, a push-in) and a few grey levels, on one seed.
