# t1795: reference pictures with start + last going dark: colour-space issue?

State (run 7081, 12-13):
- Step 1 (code read on origin/ltx-rt b5fe2096ada7) done. No colour-space difference between the paths:
  load (PIL, exif_transpose, RGB: pipeline_minimax_h3.py:2876 / references.py:161), scale (uint8/255,
  ImageNet mean/std: conditioning.py:42-47 / references.py:195-210, or raw uint8 + pixel_norm on device for both),
  VAE encode (seed-42 sample, fp16 round trip, latent mean/std: conditioning.py:55-84 used by both),
  noise to 0.999 (pipeline l.2989 / l.3168). The authors' code does the same (encoders.py:102-136).
  Export: device rgb_to_yuv BT.601 limited, untagged mp4; read scripts compare stored Y with 16 + y*219/255. Consistent.
  Video references: PyAV rgb24 (packing_ref2va.py:741), same as the authors' (references.py:273-286); depends on the
  file's colour tags (open point, tested in step 2).
- First note posted about 15:02 PST.
- Step 2: script tt-project/t1795/colour1795.py (project root, tp-commit it), run detached as `colour1795`
  (log and .rc in the run folder), JSON at /home/smarton/fasth3/data/ref-colour/colour1795.json.
- Next: read the JSON, post `ttp note "COLOUR: no|yes ..."`, write /home/smarton/fasth3/private/ref-colour/COLOUR.md,
  tp-commit the script, write result.json (no_push when no code change).
- Record that already argues "no": task 1524 arm lxr-fl (reference route, first + last only, no sheet): stored Y
  frame 0 121.9, frame 24 90.8, frame 120 91.0, frame 242 121.8: the anchored frames sit at the pictures' level,
  the dip is between them. A range or gamma mismatch would shift the anchored frames too.
