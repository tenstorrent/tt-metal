"""Task 1341: the plain-text table of the per-frame re-read, from rows-perframe-1341.json."""
import json
import sys

D = "/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export/"
d = json.load(open(D + "rows-perframe-1341.json"))
rows = {r["cell"]: r for r in d["rows"]}
L = []
p = L.append
p("ErosMax 768x768 4 s (107 frames), two passes (8 + 3 LCM) against one pass (6 Euler), same noise.")
p("Task 1341: the still-pixel luma mark at the last measured frame (106) with the still set picked at that frame.")
p("Rule, written before this read (06:58 PST 12-05): RULE-LUMA-PERFRAME.txt, sha256 " + d["rule_sha256"][:16] + "...")
p("Read from the exported clips task 1318 kept; nothing was rendered. Unit: stored levels (16-235), the unit")
p("TABLE-LUMA-STILL-3SEEDS.txt prints for still pixels (1 stored level = 1.164 full-range grey levels).")
p("Reading = |offset of two passes from the picture| - |offset of one pass|; + = two passes further off.")
p("Offsets are signed: + = brighter than the picture, - = darker.")
p("")
p("cell        table reading   per-frame   one pass   two passes   set share   counted")
p("            (printed)       reading     offset     offset       of frame")
for ex in ("plain", "sharp"):
    for s in (42, 44, 43):
        r = rows["s%d-%s" % (s, ex)]
        p("%-10s  %+6.2f (%+5.1f)   %+7.2f     %+6.2f     %+6.2f       %4.1f%%       %s" % (
            r["cell"], r["table_reading_recomputed"], r["table_reading_printed"], r["perframe_reading"],
            r["perframe_offset_one_pass"], r["perframe_offset_two_pass"], 100 * r["perframe_set_share"],
            "no: too few still pixels (under 5%)" if r["too_few"] else "yes"))
    m = d["means"][ex]
    p("mean %-5s  %+6.2f           %s   (set share mean %.1f%%; seeds counted: %s)" % (
        ex, m["table_mean_recomputed"],
        "none" if m["perframe_mean"] is None else "%+7.2f" % m["perframe_mean"],
        100 * m["share_mean"], m["seeds_counted"] or "none"))
    p("")
p("('sharp' = the same-export pair: unsharp=5:5:0.5:5:5:0 on both arms.)")
p("")
p("Decision by the rule: the common still set is under 5% of the frame on 3 of 3 seeds, on both exports.")
p("Rule (a): with 2 of 3 seeds too few, the mark cannot be read on still pixels at that frame and the shape stays.")
p("ErosMax 768x768 4 s STAYS on FastH3's two-pass shapes list. No list change, no note to sulphur.")
p("The per-frame readings above (+27 to +44) are given, not counted: they sit on 0.9% to 3.6% of the frame.")
p("")
p("Why the table's +9.4 mean at frame 106 is not a reading of still pixels (side figures, decide nothing):")
p("seed  table set still at 106   still at 106 alone       whole frame offset at 106   table-set offset at 106")
p("      (one pass / two passes)  (one pass / two passes)  (one pass / two passes)     (one pass / two passes)")
for s in (42, 44, 43):
    r = rows["s%d-plain" % s]
    p("s%d   %4.1f%% / %4.1f%%            %4.1f%% / %4.1f%%            %+6.1f / %+5.1f              %+5.1f / %+5.1f" % (
        s, 100 * r["table_set_still_at_106"][0], 100 * r["table_set_still_at_106"][1],
        100 * r["set_share_one_pass_alone"], 100 * r["set_share_two_pass_alone"],
        r["whole_frame_offsets"][0], r["whole_frame_offsets"][1],
        r["table_set_offsets"][0], r["table_set_offsets"][1]))
p("(plain exports; the same-export pair is within 0.3.)")
p("- Only 2% to 10% of the table's still set (picked at frames 8 and 24) is still at frame 106.")
p("- On the whole frame inside the border, one pass is 11 to 14 stored levels darker than the picture at")
p("  frame 106 and two passes are closer on all three seeds (+6.7, -0.9, -4.6).")
p("")
p("Other still-set bounds, plain exports (decide nothing; all under 5% too):")
p("seed  bound 2 (share, reading)   bound 4 (share, reading)   no surround taken off (share, reading)")
for s in (42, 44, 43):
    e = rows["s%d-plain" % s]["extra"]
    p("s%d   %4.1f%%  %+6.1f             %4.1f%%  %+6.1f             %4.1f%%  %+5.1f" % (
        s, 100 * e["bound2"]["share"], e["bound2"]["reading"], 100 * e["bound4"]["share"], e["bound4"]["reading"],
        100 * e["no-surround"]["share"], e["no-surround"]["reading"]))
p("")
p("Sheet (seed 42, same-export pair, the largest per-frame reading): " + d["sheet"])
p("AI look at the sheet, no person looked: at frame 106 neither arm shows the start picture's scene any more")
p("(the green shop sign behind the animals is gone in both, shelves of plants and a window are there instead,")
p("both animals have moved). The outlined set is scattered specks plus a patch in the top-left corner and on")
p("the hose reel; in the top-left the clips show a bright window where the picture has the green sign, so the")
p("large offsets there compare different content, not the same content at a different brightness.")
p("")
p("Not checked: no person watched the clips or the sheet; no VBench run; only this shape; the exported clips")
p("were read, not the lossless frames; frames 8 and 24 keep the table's reading.")
p("Tool note: /home/smarton/chat-run/perframe.py changed at 05:58 PST 12-05 (sha256 " + d["perframe_py_sha256"][:12] + "..., a window")
p("option); this read does not run it, it repeats its figures and reproduces the printed table readings.")
p("Rows as JSON: " + D + "rows-perframe-1341.json; script: tt-project/t1341/perframe1341.py (sha256 " + d["script_sha256"][:12] + "...).")
out = D + "TABLE-LUMA-PERFRAME-1341.txt"
open(out, "w").write("\n".join(L) + "\n")
sys.stdout.write("wrote %s (%d lines)\n" % (out, len(L)))
