# Task 1177: pass/miss rules, written 15:59 PST 2026-12-02 before this run opened any clip, crop or sheet

This run has read task 1140's TABLE.txt numbers (still-window flicker, sharpness shares, luma fits, cut
frames). It has opened no clip, crop, strip, sheet or page picture. These rules are not rewritten after.

Measures are on the served export (x264 veryfast crf 17, no sharpen), with the tools in /home/smarton/chat-run.

## Look A: defaults against disabled (ltx-rt, same file, same start noise)

"Looks the same" holds only if all of these hold, on the clips and on the crops both:
1. Same content: the same subject, layout, colours and camera path at frames 0, 24, 60, 120, 200, 242, and
   a scene cut (if any) in both arms within 3 frames of each other. A cut in one arm only, or cuts more
   than 3 frames apart, is a miss ("content differs"), whatever the other numbers say.
2. Flicker on still windows (first.py; hedgehog: sign text 1150,300,192 and leaves 0,270,192): the defaults
   arm is at most 0.20 grey levels a frame, or at most 0.05 above the disabled arm. Above 0.30 is shimmer.
3. Sharpness of frames 0-24 as a share of the start picture's (hedgehog) or of the clip's own frames 48-72
   (alley, no start picture): the lowest share of the defaults arm is no more than 0.10 below the disabled
   arm's.
4. Brightness: mean luma of the defaults arm stays within 4 grey levels of the disabled arm's at frames 0,
   8, 24, 120; and the luma-fit gain of frame 8 within 0.03 and its offset within 2 of the disabled arm's.
5. Temporal crops (256 px region, 8 consecutive frames, 4x, same region in both arms) and the alley face
   crops: no tile seams, no blocks, no boiling texture in the defaults arm that the disabled arm lacks.
   Seen in the crops is enough for a miss, even with numbers inside 2-4.

Any miss: the answer is "not the same", naming which line missed. All hold: "the same".

## Look B: ours against main (the disabled arm of ltx-rt against tt-metal main ef845e9eb28a)

The two arms load the model differently (single file against folder copy) and the trees differ, so the
latents need not match bit for bit. "The same" by lines 1-5 above with the main arm in the disabled arm's
place and the ltx-rt disabled arm in the defaults arm's place. A difference that is in the main arm too
(for example a cut at the same frame) is the model's, not ours.

## Look C: Sulphur 3 + HyperFlow 8 through the folder copy is "a clean clip"

Clean only if: no scene cut; flicker on both still windows at most 0.20; lowest sharpness share of frames
0-24 at least 0.60 and no drop of more than a third from frame 0 to 8; mean luma within 4 grey levels of
frame 0 at frames 8, 24, 120; no seams, blocks or boiling in the temporal crops; and the content holds the
start picture's subject through the clip (a dissolve into another picture is a miss, named as such).
"Holds its look" beside base H3 + HyperFlow 8: the same lines, each no worse than the base H3 clip by more
than the margins of look A.

## Look D: the 1344x768 brightening of Sulphur 3 + LightX2V

Measure: mean luma against frame 0 (dark.py curve) at frames 1, 2, 4, 8, 12, 24, 48, 120, and the luma fit
of frames 0, 8, 24, 120. Ours showed +10.8 (job 192, defaults) and +9.2 (job 193, the four off) at frame 8.
- "The model's behaviour at that size": the main clip's rise at frame 8 is at least 6 grey levels and
  within 3 of job 193's (+9.2), and the curve has the same shape (rises by frame 8, stays up through
  frame 48).
- "Ours": the main clip's rise at frame 8 is under 3 grey levels.
- Between (3 to 6, or a different shape): "partly ours", said as that, with both curves.
The main clip must come from the same start noise (sha256 3cf73970d8b8d41b video) or the comparison is void.

## Not rules of this task

No speed number is read or reported. VBench was not ordered by this spec's forms; if it is not run, the
hand-off says so under "not checked".
