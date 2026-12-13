# t1795: is the darkening of clips with reference pictures a colour-space issue?

Answer so far: NO. No code change. No device job ran; nothing was put on yyz2-d30u08.

## Done
- Code read and path table: /home/smarton/fasth3/private/ref-colour/COLOUR.md.part1 (page head + section 1).
- CPU evidence, picture part (in /home/smarton/fasth3/data/ref-colour/colour1795.json):
  - ramp 0..255: start-picture normaliser = reference normaliser = the authors' formula (max abs diff 0.0); full range, straight line.
  - anchor-first.png: encoder input equal on the 4 paths (max abs diff 0.0); rows PCC 1.0, max abs diff 0.0, mean offset 0.0
    (start path against anchored reference, free reference, the authors' code).
  - first.jpg 1920x1088: cover-crop keyframe = anchored reference (0.0); the stretched first keyframe differs by geometry only
    (rows PCC 0.973, mean offset 0.0025; luma 124.64 against 125.02).
- Note `COLOUR: no ...` posted 15:25 PST (picture part). Obligation o879 progress recorded 15:17 PST.

## Running (15:37 PST)
- First run died at the video part (dataclass in utils/video.py needs the module in sys.modules: fixed).
- Restarted in resume mode: `COLOUR1795_RESUME=1`, detached as colour1795r
  (rc: tt-project/state/runs/7081/colour1795r.rc, log colour1795r.log, ends with DONE).
  It adds: device rows of record (anchors.pt of t1524 lxr-fl) against CPU rows, video-file rows
  (rows only for ours_export, bt709_tv_untagged, bt601_full_untagged; uint8 frame diffs for all 7 files),
  record_1524_lxr_fl, mismatch_signatures.

## Next
1. When colour1795r.rc exists: read keys `device_rows_1524`, `video`, `record_1524_lxr_fl`, `mismatch_signatures`.
2. Run the supplement (whole tensors, no VAE): `COLOUR1795B_NO_VAE=1 fasth3-cpu <ref venv python> tt-project/t1795/colour1795b.py <worktree>`
   -> colour1795b.json.
3. Page: write COLOUR.md.part3 (what is ruled out, the suspect left), then `python3 tt-project/t1795/page1795.py`
   -> /home/smarton/fasth3/private/ref-colour/COLOUR.md.
4. Second note (video files, device rows); tp-commit colour1795.py, colour1795b.py, page1795.py; `tp-commit --check`.
5. `ttp obligation receipt o879 "<evidence>"`; result.json (status done, no_push, message for chat c3897f6) by 16:26 PST.

## Suspect left
The reference route itself (reference transformer + 4-step adapter, video shift 12, sigmas .973/.923/.8): the authors' code
gives the same dip from the same PNGs through its own loader (-7.0/-28.3/-35.6 against ours -7.1/-22.9/-25.7 at frames 8/24/120).
In t1524 lxr-fl the anchored frames sit at the pictures' level (121.9 and 121.8) and only the middle dips (90.8 at frame 24).

## State at 15:49 PST (after the 5th compaction)

Main CPU run ended rc 0 (`colour1795r`, resume mode); `/home/smarton/fasth3/data/ref-colour/colour1795.json` is whole.
- device rows of record (t1524 lxr-fl anchors.pt, reference route) against CPU fp32 start-picture rows:
  first PCC 0.999938, max abs 0.581, mean offset 0.0005; last PCC 0.999948, max abs 0.564, mean offset 0.0006.
- video files as reference (frame 12 against the PNG; our decode = the authors' decode in every file):
  own export luma -1.26, rows PCC 0.9909; BT.709 limited tagged -1.28; BT.709 limited untagged +1.33 with a
  green tint (+2.4 G; read as BT.601); full-range tagged -0.74 / -0.78. All about 1 level: not the 46-65 level dip.
- record lxr-fl seed 44 (raw clip Y mean): frame 0 121.90 (-3.1 from the first picture), 8 112.57, 24 90.76,
  120 91.00, 242 121.80 (-2.3 from the last picture).
- signatures on this picture (mean luma): range mismatch only -1.6 / +1.8; gamma -50.6 / +46.5.
  So the mean alone cannot exclude a range step at the anchors: frames1795.py fits the tone line (slope).

Next, in order (one CPU process at a time, each seconds):
1. `fasth3-cpu <ref venv python> tt-project/t1795/colour1795b.py <worktree>` -> colour1795b.json (whole tensors).
2. `fasth3-cpu <ref venv python> tt-project/t1795/frames1795.py` -> frames1795.json (slope of frame 0 / last frame
   against the pictures, arms lx-fl, lxr-fl, lxr-rfl, hfr-fl, hfr-rfl).
3. fix COLOUR.md.part3 (export/read bullet said "within 0.4": wrong) and 2e wording in page1795.py; run page1795.py.
4. second `COLOUR` note; tp-commit t1795 files; `ttp obligation receipt o879`; result.json (done, no_push).
