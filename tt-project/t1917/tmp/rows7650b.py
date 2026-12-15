import io, sys
F = "/home/smarton/fasth3/private/t1917/ROWS.md"
L = io.open(F, encoding="utf-8").read().split("\n")
def find(prefix, start=0):
    for i in range(start, len(L)):
        if L[i].startswith(prefix):
            return i
    sys.exit("not found: " + prefix)
i = find("column (R3 decoded its 243 frames by 04:05 PST 12-15; the sheet job")
L[i] = "column (R3 decoded its 243 frames by 04:05 PST 12-15; the sheet with all three columns was written 04:37 PST 12-15 by job t1917-sheet3). Built by `tt-project/t1917/sheet1917.sh`."
i = find("clip the device's camera moves in on the two characters")
L[i:i+1] = [
 "clip the device's camera moves in on the two characters where the fp32 clip keeps its distance (frames 60 and 120).",
 "",
 "Pixels of the authors' half-precision run against their fp32 run (raw decode, 243 frames, pix-r3-half.txt), beside",
 "the device's row:",
 "",
 "| frame | 0 | 8 | 24 | 60 | 120 | 180 | 234 | 242 |",
 "|---|---|---|---|---|---|---|---|---|",
 "| half precision against fp32, dB | 44.19 | 24.96 | 17.49 | 13.85 | 13.77 | 23.90 | 27.95 | 44.26 |",
 "| device against fp32, dB | 42.47 | 24.22 | 17.30 | 14.15 | 14.15 | 24.49 | 29.61 | 43.01 |",
 "",
 "Half precision by span of frames: 0: 44.19; 1-8: 27.02; 9-46: 17.60; 47-144: 13.94; 145-234: 22.86; 235-241: 32.64;",
 "242: 44.26; whole clip 19.03 dB (mean luma offset +3.78 grey levels, +7.23 in frames 47-144). On the sheet the",
 "half-precision clip, like the device's, moves the camera in on the two characters at frames 60 and 120 where the",
 "fp32 clip keeps its distance; all three clips are sharp and whole. Posted as a ROWS note 04:37 PST 12-15 (to",
 "ltx-rt-mac as 6d92c1f77d1fba64).",
]
i = find("  differ most in the middle (14.2 dB at frames 60 and 120); both are sharp and whole, the motion differs. The same")
L[i:i+2] = [
 "  differ most in the middle (14.2 dB at frames 60 and 120); both are sharp and whole, the motion differs. The",
 "  authors' half-precision clip reads the same against fp32 (44.2 dB at the first and last picture, 13.8 dB at",
 "  frames 60 and 120; whole clip 19.0 dB) and shows the same kind of difference on the sheet (the camera moves in",
 "  in the middle of the clip): reading (c) in pixels too.",
]
i = find("column (R3's decode ended 04:05 PST with 243 frames; the sheet job t1917-sheet3 runs since 04:32 PST).")
L[i] = "column were written 04:37 PST by the sheet job t1917-sheet3 (R3's decode ended 04:05 PST with 243 frames)."
io.open(F + ".tmp", "w", encoding="utf-8").write("\n".join(L))
