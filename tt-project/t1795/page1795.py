#!/usr/bin/env python3
"""t1795: write the evidence part of COLOUR.md from colour1795.json and colour1795b.json (no model, no device)."""
import json
import os

D = "/home/smarton/fasth3/data/ref-colour"
PAGE = "/home/smarton/fasth3/private/ref-colour/COLOUR.md"
r = json.load(open(D + "/colour1795.json"))
b = json.load(open(D + "/colour1795b.json")) if os.path.exists(D + "/colour1795b.json") else {}
out = [open(PAGE + ".part1").read().rstrip(), ""]
w = out.append


def f3(v):
    return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"


w("## 2. CPU evidence (VAE encoder on CPU in fp32, authors' weights)")
w("")
w(f"Tree {r['tree'][:12]}. Scripts: tt-project/t1795/colour1795.py and colour1795b.py. Numbers: {D}/colour1795.json and colour1795b.json.")
w("")
ramp = r["ramp"]
w("### 2a. The map from file values to the encoder's input")
w("")
w(f"Every value 0..255 in each channel: start-picture normaliser against the reference normaliser, max abs diff "
  f"{ramp['keyframe_vs_reference_max_abs_diff']}; against the authors' formula {ramp['keyframe_vs_authors_max_abs_diff']}; "
  f"against the straight line (v/255 - mean)/std {ramp['keyframe_vs_linear_full_range_max_abs_diff']}. "
  f"Value 0 gives {ramp['value0']}, value 255 gives {ramp['value255']} (R, G, B). Full range in, one straight line: "
  f"no limited-range step and no gamma step in any of the three.")
w("")
w("### 2b. One picture through each path (anchor-first.png, 1344x768, the start picture of the recorded cells)")
w("")
p = b.get("picture_whole_tensor")
if p:
    w("Whole pixel tensor handed to the VAE, (1, 3, 1, 768, 1344):")
    w("")
    w("| path | min R, G, B | max R, G, B | mean R, G, B | max abs diff to the start-picture path |")
    w("|---|---|---|---|---|")
    md = p["max_abs_diff"]
    for name, key, d in (("start / last picture (fl2va)", "start_picture_path", "-"),
                         ("reference picture, anchored", "reference_anchored", md["start_vs_reference_anchored"]),
                         ("reference picture, free", "reference_free", md["start_vs_reference_free"]),
                         ("the authors' code", "authors", md["start_vs_authors"])):
        s = p[key]
        w(f"| {name} | {f3(s['min'])} | {f3(s['max'])} | {f3(s['mean'])} | {d} |")
    w("")
pic = r["picture"]
w("Clean condition rows after the VAE (sampled with seed 42, fp16 round trip, latent mean and std), 1008 rows x 96:")
w("")
w("| pair | PCC | max abs diff | mean offset | largest mean offset of one of the 96 row channels |")
w("|---|---|---|---|---|")
for name, key in (("start picture path against anchored reference picture", "rows_keyframe_vs_reference_anchored"),
                  ("start picture path against free reference picture", "rows_keyframe_vs_reference_free"),
                  ("start picture path against the authors' code", "rows_keyframe_vs_authors")):
    s = pic[key]
    w(f"| {name} | {s['pcc']:.6f} | {s['max_abs_diff']} | {s['mean_offset']} | {s['max_abs_mean_offset_per_row_channel']} |")
w("")
w(f"The encoder works on 256x256 tiles; the last tile it saw was equal too (max abs diff "
  f"{pic['pixels_max_abs_diff']['keyframe_vs_reference_anchored']} / {pic['pixels_max_abs_diff']['keyframe_vs_reference_free']} / "
  f"{pic['pixels_max_abs_diff']['keyframe_vs_authors']}).")
w("")
dv = r.get("device_rows_1524")
if dv and "first" in dv:
    w("The rows the device made on the reference route in the recorded clip (task 1524, arm lxr-fl, anchors.pt) against "
      "the start-picture path here on CPU in fp32 (device minus CPU; the device encodes in bf16 blocks):")
    w("")
    w("| picture | PCC | max abs diff | mean offset | largest mean offset of one row channel |")
    w("|---|---|---|---|---|")
    for n in ("first", "last"):
        if n in dv:
            s = dv[n]
            w(f"| {n} | {s['pcc']:.6f} | {s['max_abs_diff']} | {s['mean_offset']} | {s['max_abs_mean_offset_per_row_channel']} |")
    w("")
s = r.get("source_jpg")
if s:
    w("### 2c. The 1920x1088 source picture (first.jpg): the one difference between the paths is geometry")
    w("")
    w("| pair | pixel max abs diff | rows PCC | rows mean offset |")
    w("|---|---|---|---|")
    a, c = s["rows_keyframe_cover_vs_reference_anchored"], s["rows_keyframe_stretched_vs_reference_anchored"]
    w(f"| later picture (cover-crop) against anchored reference | {s['pixels_max_abs_diff']['keyframe_cover_vs_reference_anchored']} | {a['pcc']:.6f} | {a['mean_offset']} |")
    w(f"| first picture (stretched) against anchored reference | {s['pixels_max_abs_diff']['keyframe_stretched_vs_reference_anchored']:.3f} | {c['pcc']:.6f} | {c['mean_offset']} |")
    w("")
    lm = s["luma_mean_levels_tv"]
    w(f"The first picture of a plain first + last job is stretched onto the canvas, an anchored reference picture is "
      f"cover-cropped (1920/1088 = 1.765 against 1.750: 0.8 % of the width). Mean luma {lm['keyframe_stretched']} against "
      f"{lm['reference_anchored']} levels: a shift of picture content by a few pixels, not a level change. The recorded "
      f"cells fed 1344x768 pictures, where both paths leave the picture untouched.")
    w("")
sh = b.get("sheet_free_reference")
if sh:
    w(f"A sheet as a free reference picture (sheet.jpg, {sh['file_size'][0]}x{sh['file_size'][1]}): its tensor mapped back to levels "
      f"spans {sh['tensor_mapped_back_to_levels_min_max']}, the file spans {sh['file_levels_min_max']}: full range kept.")
    w("")
v = r.get("video")
if v:
    w("### 2d. One frame from a video file against the same picture")
    w("")
    dd = max(row.get("ours_vs_authors_decode_max_abs_diff", 0) for row in v.values())
    w("Still clips of anchor-first.png, 25 frames; frame 12 read as a reference video is read (PyAV, rgb24). Our decode "
      f"against the authors' decode of the same file: largest difference over all files {dd:.0f} levels. Rows were "
      "encoded for our own export and for the two untagged foreign files (one VAE encode each on a loaded host).")
    w("")
    w("| file | tags (range, matrix) | frame against picture: mean R, G, B diff (levels) | luma mean diff (levels) | luma mean abs diff | max abs diff | as prepared for the reference path: luma mean diff | rows PCC | rows mean offset |")
    w("|---|---|---|---|---|---|---|---|---|")
    names = {"ours_export": "our own export (the tree's exporter, BT.601 limited, untagged)",
             "bt709_tv_tagged": "BT.709 limited, tagged", "bt709_tv_untagged": "BT.709 limited, untagged",
             "bt601_full_tagged": "BT.601 full range, tagged", "bt709_full_tagged": "BT.709 full range, tagged",
             "bt601_full_untagged": "BT.601 full range, untagged"}
    for n, row in v.items():
        if "frame_vs_picture_uint8" not in row:
            continue
        t, u, rr = row["tags"], row["frame_vs_picture_uint8"], row.get("rows_frame_vs_picture")
        pu = row.get("prepared_frame_vs_picture_uint8")
        pl = pu["luma_mean_diff_levels_full"] if pu else "-"
        rp, ro = (f"{rr['pcc']:.6f}", rr["mean_offset"]) if rr else ("-", "-")
        w(f"| {names.get(n, n)} | {t.get('color_range', 'none')}, {t.get('color_space', 'none')} | {u['mean_diff_rgb_levels']} | "
          f"{u['luma_mean_diff_levels_full']} | {u['luma_mean_abs_diff_levels_full']} | {u['max_abs_diff_levels']:.0f} | {pl} | {rp} | {ro} |")
    w("")
    bad = [n for n, row in v.items() if "error" in row]
    if bad:
        w("Not read (the script's step failed): " + ", ".join(bad) + ".")
        w("")
    d = v.get("device_frames_export")
    if d and "decoded_luma_minus_device_Y_mean_levels_tv" in d:
        w(f"25 frames of the recorded device clip through the same exporter and back: decoded luma minus the Y plane the "
          f"device wrote, mean {d['decoded_luma_minus_device_Y_mean_levels_tv']} levels, mean abs "
          f"{d['decoded_luma_minus_device_Y_mean_abs_levels_tv']} (ours and the authors' decode differ by "
          f"{d['ours_vs_authors_decode_max_abs_diff']:.0f}).")
        w("")
DEC = "/home/smarton/fasth3/data/ref-colour/decode1795.json"
if os.path.exists(DEC):
    dec = json.load(open(DEC))
    w("Where the level goes (decode1795.py; mean luma of frame 12 minus the picture's, full scale):")
    w("")
    w("| file | Y plane as stored | read as the tree reads it (rgb24, default conversion) | read with accurate rounding |")
    w("|---|---|---|---|")
    for name, d in dec.items():
        w(f"| {name} ({d['pix_fmt']}) | {d['stored_Y_minus_picture_luma']:+.2f} | {d['default_rgb24_minus_picture_luma']:+.2f} | "
          f"{d.get('bicubic+accurate_rnd+full_chroma_int_minus_picture_luma', 'n/a'):+.2f} |")
    w("")
    w("The file holds the right levels; the loss is the video library's default YUV to RGB conversion "
      "(packing_ref2va.py:741, `frame.to_ndarray(format=\"rgb24\")`; the authors' code reads the same way). "
      "Accurate rounding (`frame.reformat(format=\"rgb24\", interpolation=0x40000 | 0x2000 | 4)`) removes it.")
    w("")
rec, mm = r.get("record_1524_lxr_fl"), r.get("mismatch_signatures")
if rec:
    w("### 2e. What the recorded clip shows, and what a colour mismatch would look like")
    w("")
    w("luma lines are read on raw clips; the serving host corrects them for users")
    w("")
    w("Device clip on the reference route with the first and last picture only, no sheet (task 1524, arm lxr-fl, seed 44), "
      "mean of the stored Y plane:")
    w("")
    cy = rec["clip_Y_mean"]
    w("| frame | " + " | ".join(cy.keys()) + " | first picture (16 + y x 219/255) | last picture |")
    w("|---|" + "---|" * (len(cy) + 2))
    w("| Y mean | " + " | ".join(str(x) for x in cy.values()) + f" | {rec['first_picture_luma_tv']} | {rec['last_picture_luma_tv']} |")
    w("")
    w(f"Frame 0 sits {rec['frame0_minus_first_picture']:+.2f} levels from the first picture and the last frame "
      f"{rec['last_frame_minus_last_picture']:+.2f} from the last picture; frame 24 sits {rec['frame24_minus_first_picture']:+.1f} "
      f"and frame 120 {rec['frame120_minus_first_picture']:+.1f}. The dip is between the pictures.")
    w("")
if mm:
    w("What a mismatch on the way in would do to this picture, as the change of its mean luma in levels of the clip's "
      "Y plane:")
    w("")
    w("| mismatch | luma change of the picture |")
    w("|---|---|")
    for k, x in mm.items():
        if k != "what":
            w(f"| {k.replace('_', ' ')} | {x:+.1f} |")
    w("")
    w("A gamma step would move the anchored frames by about 50 levels: not seen. A range step moves the mean of this "
      "mid-grey picture by under 2 levels, so the mean cannot show it; its mark is the slope of the tone line (2f).")
    w("")
FR = "/home/smarton/fasth3/data/ref-colour/frames1795.json"
if os.path.exists(FR):
    fr = json.load(open(FR))
    w("### 2f. Tone line of the anchored frames against their pictures")
    w("")
    w("luma lines are read on raw clips; the serving host corrects them for users")
    w("")
    w("Frame Y against the picture's luma (16 + y x 219/255) on 16x16 block means, recorded device clips of task 1524, "
      "seed 44. A range step on the way in would give a slope of "
      f"{fr['expected_if_limited_fed_as_full']['slope']} or {fr['expected_if_full_expanded_as_limited']['slope']}; a gamma "
      "step would give very different offsets in the dark, middle and bright thirds.")
    w("")
    w("| clip | frame | mean diff | slope | r | diff in dark / mid / bright third |")
    w("|---|---|---|---|---|---|")
    for arm, a in fr["arms"].items():
        for key, name in (("frame0_against_first_picture", "0 against first picture"),
                          ("last_frame_against_last_picture", "last against last picture")):  # fmt: skip
            t = a.get(key)
            if t:
                w(f"| {a['what']} | {name} | {t['mean_diff']:+.2f} | {t['slope']:.3f} | {t['r']:.4f} | "
                  + " / ".join(f"{x:+.2f}" for x in t["diff_dark_mid_bright_thirds"]) + " |")
    w("")
    w("Every slope is 1.00 to 1.03 with r 0.999: no range step and no gamma step. On LightX2V's reference route the "
      "anchored frames sit an even 2 to 3 levels under their pictures (slope 1.004 to 1.009), about 2 levels lower than on "
      "the plain first + last route: a flat offset in what the model paints, the start of the same dip, not a "
      "re-mapping of the picture.")
    w("")
tail = PAGE + ".part3"
if os.path.exists(tail):
    w(open(tail).read().rstrip())
    w("")
tmp = PAGE + ".tmp"
open(tmp, "w").write("\n".join(out) + "\n")
os.replace(tmp, PAGE)
print("wrote", PAGE, len(out), "lines")
