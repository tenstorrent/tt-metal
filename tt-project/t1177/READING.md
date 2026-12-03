# Task 1177: the looks, judged by RULE.md (written 15:59 PST 12-02, before any clip was opened)

Read 16:05-16:50 PST 2026-12-02. How I read: whole-frame sheets (frames 0, 24, 60, 120, 200, 242 and the frames
around each change), temporal crops (one 256 px region, 8 consecutive frames at 4x, the same region in every arm,
with the change to the next frame x8 under each) and the numbers of task 1140's page (first.py, dark.py, method1140)
on the served export (x264 veryfast crf 17). I did not watch the clips play; motion is read from consecutive frames
and their change frames. A number is quoted only where sheets and crops show the same thing.
All clips: /home/smarton/fasth3/private/sulphur3/clips/ (1344x768, 243 frames). Sheets:
/home/smarton/fasth3/private/sulphur3/tcrop/ (4x) and tcrop/read/ (the sheets I opened).

## Hedgehog start frame, seed 44, Sulphur 3 at 50 steps (49 forwards)

Clips: main s3h-ex4s-10-f49-e-s44.mp4 (job 163), seven off s3-ex4s-10-f49-d-s44.mp4 (job 142), tree defaults
s3-ex4s-10-f49-a-s44.mp4 (job 156). Start noise sha256 video 3cf73970d8b8d41b in all three.

Look B, ours with every change off against tt-metal main: THE SAME by all five lines.
  1 content: same scene, colours and slow push-in to frame 60; both cut hard to a closer shot in front of garden
    shelves at frame 114 (113 old shot, 114 new, in both). The cut is the model's on this prompt and seed, not ours.
    After the cut the two shots differ in detail: ours keeps the green sign at the right and shows the hose reel from
    the side; main has a small sign at the top right and the reel from the front.
  2 still windows to the cut: 0.126 (sign text) and 0.115 (leaves) grey levels a frame against main's 0.131 and 0.12.
  3 sharpness of frames 0-24, lowest share of the start picture's: 0.891 against main's 0.912.
  4 mean luma at frames 0 / 8 / 24 / 120: 122.9 / 123.9 / 123.3 / 128.3 against 122.8 / 124.2 / 123.8 / 130.7; luma
    fit of frame 8: 0.858 x picture + 14.4 against 0.864 x + 13.6.
  5 crops: sign text the same and still, change frames near black; fur crisp before and after the cut; no seams,
    no blocks, no boiling in either.

Look A, the tree's defaults against every change off: NOT THE SAME, by line 1 (content).
  1 content: the defaults arm cuts to the closer shot at frame 104 (103 old shot, 104 new), 10 frames before the
    other two arms (114). The rule allows 3. Before the cut and after it the scene, colours and camera are the same.
  2 still windows to the cut: 0.165 and 0.161 against 0.126 and 0.115: higher, under the 0.20 line. Holds.
  3 sharpness, lowest share of the start picture's: 0.791 against 0.891: 0.100 below, the rule's margin is 0.10, so
    it holds at the very edge. The crops show the same thing: sign 125 against 144, fur 131 against 154 (variance of
    the Laplacian, 8 frames from frame 60): the defaults arm is a little softer.
  4 mean luma 122.8 / 124.5 / 124.6 / 131.5 against 122.9 / 123.9 / 123.3 / 128.3 (frame 120 is after the cuts);
    fit of frame 8: 0.859 x + 14.9 against 0.858 x + 14.4. Holds.
  5 crops: no seams, no blocks, no boiling in either. Holds.
What I see: three good clips of one scene. With every change off our tree gives main's clip up to the cut frame; the
tree's defaults move the cut 10 frames earlier and soften the first second a little.

## Alley with the sitting person, text only, seed 6, Sulphur 3 at 50 steps (49 forwards)

Clips: main s3h-alley-10-f49-e-s6.mp4 (job 163), seven off s3-alley-10-f49-d-s6.mp4 (job 140), tree defaults
s3-alley-10-f49-a-s6.mp4 (job 154). Start noise sha256 video 4e80fa05c9671667 in all three.

Looks A and B: NOT THE SAME, by line 1 in every pair.
  1 content: three different alleys from the first frame on. Same subject (white alley, blue door at the end, a
    scooter, a seated person by the door), same colours, same forward camera move, no cut in any. Main's door is
    arched, ours with every change off has a rectangular door and a big potted climber at the left, the defaults arm
    a slightly arched door with red marks and, from frame 200, a rough wavy plaster wall at the left.
  4 mean luma at frames 0 / 8 / 24 / 120: main 147.3 / 146.8 / 151.3 / 143.6; seven off 145.0 / 144.3 / 146.1 /
    145.9; defaults 153.5 / 151.0 / 156.2 / 146.5. Defaults against seven off is 8.5 apart at frame 0 and 10.1 at
    frame 24 (the rule allows 4); seven off against main 5.3 at frame 24.
  3 sharpness of frames 0-24 as a share of the clip's own frames 48-72, lowest: 0.99 / 0.91 / 0.908.
  5 crops: the faces are about 20 px wide and smeared alike in all three; the wavy wall in the defaults arm holds its
    shapes from frame to frame (a drawn texture, not boiling); pavement alike. No seams, no blocks in any.
  2 does not apply: the camera moves, so the still windows measure the move.
What I see: three sharp, clean clips of the same subject and camera move. Main differs from ours as much as ours
differ from each other (task 1140's luma PSNR: about 12 dB main against seven off, 14 dB main against defaults,
12 dB between our two), so the difference is not something the speed defaults add. My reading, not proven: a
text-only clip over 49 forwards does not keep its details between two builds or two loaders, where the hedgehog,
held by its start frame, does (main and seven off agree at 45.9 dB on frame 0 and cut at the same frame).

## Sulphur 3 + HyperFlow 8 through the folder copy, hedgehog start frame, seed 44

Clip: s3hf-ex4s-10-f8-d-s44.mp4 (job 226, the seven off). Beside it: base H3 + HyperFlow 8 as served,
clips/beside/hf-ex4-i2v-10s-s44.mp4.

Look C, a clean clip: NOT CLEAN, by the content line, one miss: a partial dissolve. The big green banner behind the
animals is intact at frames 60, 80 and 100, half faded into another picture at frame 121 (double lettering) and by
frame 160 it is a flower photo with other lettering, which stays to the end. The first sign on the price tag changes
too. The animals, the reel, the green sign at the right and the camera hold for the whole clip.
Every other line holds: no scene cut; still windows 0.177 and 0.18 (line: 0.20); lowest sharpness share 0.788
(line: 0.60), 0.848 at frame 0 and 0.89 at frame 8 (no drop); mean luma against frame 0 +0.5 / -0.2 / -1.0 at frames
8 / 24 / 120 (no brightening); crops: sign text still, no seams, no blocks, no boiling.

Does HyperFlow hold its look on Sulphur 3 as on base H3: NO. Base H3 + HyperFlow keeps the banner unchanged for the
whole clip, and it is sharper: lowest sharpness share 0.918 against Sulphur 3's 0.788 (0.13 below; the margin is
0.10), fur 234 against 130 in the crops. Still-window flicker (0.177 / 0.18 against 0.141 / 0.182), luma fit of frame
8 (0.841 x + 14.8 against 0.855 x + 13.7) and mean luma are inside the margins.
Not checked: there is no tt-metal main clip and no authors'-code reference of Sulphur 3 + HyperFlow, so whether the
banner change is the model's with this adapter or ours is open.
Seen in passing, outside this task: in the served base H3 + HyperFlow clip the hedgehog region's change frames
alternate large and small from frame to frame around frame 60 (a judder-like pattern).

## Sulphur 3 + LightX2V at 1344x768, hedgehog start frame, seed 44 (look D)

Ours: tree defaults s3lx-ex4s-10-f4-a-s44.mp4 (job 192) and seven off s3lx-ex4s-10-f4-d-s44.mp4 (job 193).
Both brighten alike: frame 0 is more muted, the picture is visibly brighter by frames 4-8 and stays so through frame
48 (dark.py curve at frame 8: +10.8 and +9.2; luma fit of frame 8: 0.895 x + 15.0 and 0.884 x + 15.1 against 0.863 x
+ 10.7 and 0.858 x + 11.4 at frame 0). Both cross-fade at frames 108-112 into a closer shot in front of garden
shelves, complete by frame 116. The seven switches are therefore not the cause of either.
For comparison, base H3 + LightX2V from the same start frame and seed in our tree does not brighten (-0.3 at frame 8,
fit of frame 8 0.879 x + 12.0; task 1140's TABLE), so the tree does not brighten every LightX2V clip.

The tt-metal main leg (s3lx-ex4s-10-f4-e-s44.mp4, main ef845e9eb28a, the folder copy + LightX2V, no switch set, the
start noise of jobs 192 and 193 checked by sha256 in the job): blx04 job 295 (16:50 to 17:00 PST 12-02) converted the
model on main and wrote its weight cache (63 G, this task's own leaf); its 570 s ended 3 s before the render could
start (exit 7, the planned outcome of a job that builds a leaf). The second job renders from that leaf and stands in
the broker's line behind 8 jobs of other tasks and projects.
VERDICT OF LOOK D: OPEN until that clip exists. Known so far: the brightening is in both of our legs alike, so the
seven switches do not cause it, and base H3 with the same adapter does not show it.

## First-pass measures (the spec's verdict and background lines; a miss here is reported, never a drop)

Background stability (tt-project/t990/bgstab.py, the sheet's rule; rows /home/smarton/fasth3/data/t1177/bg/rows.jsonl,
pictures /home/smarton/fasth3/private/sulphur3/t1177/bg/). A pair counts only when both cameras move 0.5 px a frame
or more; it is outside when the arm's swim on its own mask is over the dense side's by more than the rule's margin, or
when the arm keeps under 0.7 of the dense side's static share.
  pair (arm against dense side)                    swim dense / arm   camera px a frame   static share dense / arm   counts
  hedgehog 50 steps, defaults against seven off    0.357 / 0.261      0.009 / 0.008       0.640 / 0.632              no (still camera)
  hedgehog 50 steps, seven off against main        0.389 / 0.357      0.009 / 0.009       0.688 / 0.640              no (still camera)
  hedgehog HyperFlow 8, Sulphur 3 against base H3  0.047 / 0.046      0.004 / 0.006       0.720 / 0.722              no (still camera)
  hedgehog LightX2V, defaults against seven off    0.233 / 0.241      0.078 / 0.072       0.560 / 0.580              no (still camera)
  alley 50 steps, defaults against seven off       0.153 / 0.142      2.09 / 2.00         0.201 / 0.121              yes: OUTSIDE (static share 0.60 of dense's)
  alley 50 steps, seven off against main           0.263 / 0.153      2.80 / 2.09         0.243 / 0.201              yes: inside (swim 0.58, static share 0.83)
- No arm swims more than its dense side in any pair (swim ratio 0.58 to 1.03).
- The one miss: on the alley the defaults arm keeps 0.60 of the seven-off arm's static share (the line is 0.7). It is
  reported as the rule's letter has it. The two arms are different pictures (their static masks overlap by 0.24), so
  the measure compares two alleys, not one alley rendered two ways; I do not read it as the defaults arm swimming,
  and its swim on its own mask is below the seven-off arm's (0.142 against 0.153).

VBench (subject consistency / background consistency / imaging quality): being scored, 3 of 10 clips done at 17:03 PST.

## Should Sulphur 3's tree default turn the four off? (a proposal with its pairs, not a change)

- At full steps, on the one pair that can be judged: yes, turn them off for the full-steps baseline. Hedgehog, seed
  44: the defaults clip (s3-ex4s-10-f49-a-s44.mp4, job 156) cuts 10 frames earlier than the clip with every change
  off (s3-ex4s-10-f49-d-s44.mp4, job 142), flickers a little more in the still windows (0.165 / 0.161 against
  0.126 / 0.115) and is a little softer in the first second (0.791 against 0.891), while the clip with every change
  off matches tt-metal main (s3h-ex4s-10-f49-e-s44.mp4, job 163: cut at 114, 0.131 / 0.12, 0.912).
- At low steps: not shown. The LightX2V pair at 1344x768 (jobs 192 and 193) is one clip in every respect checked.
- The alley pair allows no call: all three legs are different pictures.
- The limit of these pairs: the "every change off" leg turns seven things off, not only the four (also the VAE
  decoder's matmul fidelity, the AdaLN precompute and the step cache). Which of them moves the cut is for the
  one-at-a-time result of the four-switches order (message id 2483); this task rendered no such pair.

## The three answers

1. Plain Sulphur 3 at full steps, main against every change off against the tree's defaults.
   Hedgehog (seed 44): every change off looks the same as main; the tree's defaults do not (cut at frame 104 instead
   of 114, a little softer). Alley (seed 6): not the same in any pair; three different alleys of one subject and
   camera move, main as far from ours as ours from each other. All six are good, clean clips.
2. Sulphur 3 + HyperFlow 8 through the folder copy: not a clean clip, by one miss: the banner behind the animals
   dissolves into another picture between frames 100 and 160. Everything else is clean. Beside base H3 + HyperFlow 8
   it does not hold its look (the base clip keeps the banner and is sharper).
3. The brightening of Sulphur 3 + LightX2V at 1344x768: open until the main clip exists (above).

## Not checked

- Nobody watched the clips play: motion was read from consecutive frames, change frames and the measures.
- No tt-metal main leg and no authors'-code reference of Sulphur 3 + HyperFlow 8: whose the banner change is, is open.
- No authors'-code reference of Sulphur 3 at full steps (sized in SIZING.md, not run): "main" is the yardstick here.
- One seed a scene. The alley cannot show what the defaults do; a start-frame scene would.
- VBench cannot judge the hedgehog cut or a dissolve, and on the alley it scores three different pictures.
