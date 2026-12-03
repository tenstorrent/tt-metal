## N2 (task #1244: a tone match that survives a change of scene; checked on the CPU, nothing rendered)
State at 08:52 PST 12-03: the rule and the CPU step are done. No clip was rendered and no device job ran.
**Reading: no candidate passed the go check that RULE-1244.txt fixed before the CPU step, so by that rule nothing was rendered. Neither a
capped match nor a reference that follows the scene is confirmed or refuted on a device. No proposal went to sulphur; the rows and what
fails went to it as a note (31ef8ed6dbe0e16a, 08:51 PST). The pick of section N
stays where it was: good while the stream stays in its first scene, not when it leaves it.**
Rule written before the CPU step: tt-project/t1244/RULE-1244.txt (08:15 PST; sha256 of its 76 lines 967c0d59...29c2c4; a dated remark
below them gives the outcome and changes no clause; copy in t1244/).
What the CPU step did (cpu1244.py through fasth3-cpu; no model, no device): it read the kept fed-back frames (a clip's last frame as a
client gets it) of task #1226's two ex6 chains (B as served, clips 1-7; C the pick, clips 2-7; clip 1's frame is one file in both: 13
different frames, 14 hops) and of task #1205's pick chain on ex4 (7 frames), and made the picture each candidate would feed to the model,
with the driver's own functions (drive_t1244.py, a copy of task #1226's driver with the new arms; never run on a device).

Candidates (all keep the rest of the pick: fed-back frames only, pin as sent, detail levelled to 0.85 after the tone step):
- (0) full match: the pick as it is, for comparison.
- (a) capped match: the pick's match with its three corrections clamped (mean offset -5 .. +5 levels, luma gain 0.9 .. 1.1, colour gain
  0.9 .. 1.1).
- (b2) reset when far: if the full match to the current reference would need more than (a)'s cap, no tone match on that hop and that frame
  becomes the reference; else the full match.
- (b1) previous reference: the full match to the start picture of the clip whose last frame is fed back.
Size order fixed in the rule, smallest first: (a), (b2), (b1).

Go check (fixed in the rule; a candidate fits when both are true on every kept frame):
- F1, ex6: the picture after the tone step stays inside clause (g)'s bands of the frame as fed back (luma mean within 8 levels, spread
  within 10%, saturation within 10%, shares under 24 and over 232 within 3 points each).
- F2, ex4: the picture fed is the pick's kept start picture (within 1 level of mean luma, 1% of spread, 1% of saturation).

| candidate | F1: ex6 frames outside the bands, of 13 (of 14 hops) | F2: ex4 frames off the pick's picture, of 7 | fits |
|---|---|---|---|
| (0) full match (the pick) | 13 (14) | 0 (identical) | no |
| (a) capped match | 11 (11) | 0 (identical: no clamp bites on ex4) | no |
| (b2) reset when far | 1 (1), by 0.2 points; it does no tone match on 11 of 13 | 0 (identical: it never resets on ex4) | no |
| (b1) previous reference | 11 (12) | 6 | no |

Frame by frame on ex6 (B = as served chain, C = the pick's chain; the number is the clip the frame ends; what is listed is what leaves
the bands, as a change from the frame as fed back). ex6's first picture: luma 125.4, spread 72.7, saturation 113.4, under 24 7.3%, over 232 7.5%.
| frame | scene | as fed back: luma, spread, sat, under 24, over 232 | (0) full match | (a) capped | (b2) reset when far | (b1) previous reference |
|---|---|---|---|---|---|---|
| B1 (= C1) | mountains | 114.5, 71.6, 119.0, 9.2%, 9.6% | MISS: luma +10.8, under24 -3.6pt, over232 +3.9pt | ok | no match: ok | MISS: luma +10.8, under24 -3.6pt, over232 +3.9pt |
| B2 | building | 111.7, 66.4, 143.2, 11.4%, 1.9% | MISS: luma +13.7, sat x0.79, over232 +8.2pt | MISS: over232 +4.7pt | no match: ok | MISS: sat x0.83, over232 +3.6pt |
| B3 | mountains | 104.7, 74.7, 142.9, 11.8%, 3.2% | MISS: luma +20.7, sat x0.79, under24 -10.4pt, over232 +10.5pt | MISS: sat x0.83, under24 -3.5pt | no match: ok | MISS: spread x0.89, under24 -7.3pt |
| B4 | building | 110.6, 65.0, 133.7, 13.9%, 0.2% | MISS: luma +14.8, spread x1.12, sat x0.85, over232 +4.2pt | MISS: sat x0.88 | no match: ok | MISS: spread x1.12, under24 +5.4pt |
| B5 | mountains | 100.9, 69.4, 141.7, 17.4%, 3.1% | MISS: luma +24.2, sat x0.80, under24 -10.1pt, over232 +7.0pt | ok | no match: ok | MISS: luma +9.7, under24 -8.1pt |
| B6 | building | 103.0, 71.2, 138.6, 21.2%, 0.7% | MISS: luma +22.2, sat x0.82, under24 -11.7pt, over232 +5.8pt | MISS: sat x0.86 | match to the frame ending clip 5: ok | ok |
| B7 | mountains | 104.3, 74.7, 136.6, 20.3%, 3.1% | MISS: luma +20.9, sat x0.83, under24 -17.0pt, over232 +7.3pt | MISS: sat x0.83, under24 -4.4pt | no match: ok | ok |
| C2 | building | 117.6, 62.8, 145.4, 8.1%, 1.6% | MISS: spread x1.15, sat x0.78, over232 +7.4pt | MISS: over232 +4.2pt | no match: ok | MISS: spread x1.13, sat x0.82, under24 +4.6pt, over232 +3.8pt |
| C3 | mountains | 100.5, 78.7, 133.7, 14.9%, 9.6% | MISS: luma +24.7, sat x0.85, under24 -14.9pt, over232 +7.2pt | MISS: sat x0.85, under24 -5.8pt, over232 -4.1pt | no match: ok | MISS: luma +17.1, spread x0.80, under24 -14.9pt, over232 -6.6pt |
| C4 | building | 129.1, 58.8, 109.4, 4.4%, 0.8% | MISS: spread x1.23, under24 +8.1pt, over232 +5.6pt | MISS: under24 +4.9pt | no match: ok | MISS: luma -25.7, spread x1.28, sat x1.22, under24 +15.8pt |
| C5 | mountains | 113.1, 70.6, 132.1, 13.5%, 7.1% | MISS: luma +12.1, sat x0.86, over232 +4.0pt | MISS: sat x0.89 | no match: ok | MISS: luma +16.0, spread x0.83, sat x0.83, under24 -13.5pt |
| C6 | building | 108.8, 74.0, 130.2, 19.4%, 3.1% | MISS: luma +16.4, sat x0.87, under24 -9.2pt | MISS: sat x0.87, under24 -4.3pt | no match: ok | MISS: under24 -5.0pt |
| C7 | mountains | 106.0, 74.0, 133.0, 15.6%, 6.1% | MISS: luma +19.3, sat x0.85, under24 -15.6pt, over232 +6.5pt | MISS: sat x0.87, under24 -7.2pt | match to the frame ending clip 6: MISS: under24 -3.2pt | MISS: under24 -3.2pt |

Why each misses:
- (a) capped match. ex6's first picture is far from both scenes as they come back: the full match would need 2.3 to 5.1 times the cap
  on every ex6 frame (on ex4: 0.56 to 0.93 times, so there the cap never bites and the fed pictures are the pick's, pixel for pixel).
  A clamp bites on all 13 ex6 frames, and the pull that is left still moves a picture by up to +5.3 levels of luma, 17% of saturation
  and 7.2 points of the share under 24. It is inside the bands only on B1 and B5.
- (b1) previous reference. The previous clip's start picture shows the other scene, so the match pulls a building frame to the
  mountains' tone and back (C4: luma -25.7, spread x1.28). On ex4 it is no longer the pick: 6 of 7 fed pictures are off (luma by up to
  -4.2 levels, spread by up to +9%, saturation by up to +8%), because a reference that moves with the stream lets the drift through.
- (b2) reset when far. One frame misses: C7 gets the full match to the frame ending clip 6 (offset +2.9, gains 1.00 and 1.02) and its
  share under 24 moves by -3.2 points against the band's 3. On the other 11 of 13 frames it does no tone match at all (the full match
  to the current reference would need 1.6 to 9.6 times the cap), so on ex6 it is the level step alone almost everywhere, and that step
  only lowers: on 6 of the 13 frames (detail already under 0.85) it would feed the frame exactly as it came back, as served does. Level 0.85
  alone did not hold on ex4 (clip 8 D 1.68, tone climbs like as served's: table T), so a render of (b2) on ex6 would most likely show
  as served's tone runaway (B: saturation 119 -> 138, under 24 9.2% -> 17.6%). That is a prediction, not a result.
- How tight F1 is: on ex4, where the pick holds over 16 clips, the pick's own tone step leaves F1's bands on 1 of the 7 kept frames (the
  frame ending clip 2: over 232 -4.2 points). F1 is ex6's check by the rule and ex4 is not judged by it; the row only says that a miss of
  (b2)'s size is one the pick lives with on ex4. By the rule it is still a miss, and the rule says no device job.

Computed after the check (not candidates of RULE-1244.txt, judged by no rule, nothing rendered; input for a later task that writes its
own rule first):
- (b3) nearest kept reference (after1244.py, after1244.txt): the references are the first picture and every fed-back frame that was far
  from all references when it came; a frame gets the full match to the nearest one if that is inside (a)'s cap, else no match. On ex6
  it matches on 2 of 14 hops (B6 to the frame ending clip 5, inside the bands; C7 to the frame ending clip 6, the same 0.2-point miss
  as (b2)) and does nothing on the other 12: even two frames of the same scene need 1.06 to 2.9 times the cap to match each other.
  On ex4 it is the pick on 7 of 7. So a reference picked by tone numbers that follows the scene comes out as "almost never match".
- The cap at tighter values (sweep1244.py, sweep1244.txt):

| cap: offset; gains | ex6 hops outside F1's bands, of 14 | ex4 frames where a clamp bites, of 7 | ex4 frames off the pick's picture (F2), of 7 |
|---|---|---|---|
| +-5; 0.90 .. 1.10 (the rule's) | 11 | 0 | 0 |
| +-4; 0.92 .. 1.08 | 9 | 2 | 1 |
| +-3; 0.94 .. 1.06 | 6 | 5 | 2 |
| +-2.5; 0.95 .. 1.05 | 5 | 7 | 4 |
| +-2; 0.96 .. 1.04 | 4 | 7 | 7 |
| +-1; 0.98 .. 1.02 | 0 | 7 | 7 (luma up to -3.2 levels, spread up to +7%, saturation up to +5%) |

  No cap value keeps ex6's fed-back pictures inside the bands and leaves ex4's pictures the pick's. The two pictures ask for opposite
  caps: ex4's own corrections use up to 0.93 of the rule's cap, and ex6 is inside the bands on every hop only at a fifth of it. Whether
  ex4 still holds with a cap that small was not rendered.

The look: sheets/t1244-fed-pictures.jpg shows, for three ex6 frames (B2, C3, C7), the frame as fed back and what (0), (a), (b2) and (b3)
would feed (each after level 0.85). (0) is visibly brighter and paler on the two mountain rows; (a), (b2) and (b3) are close to the frame
as fed back at that size. Looked at by a model, at computed stills. No clip of this task exists, so nobody watched any motion.

What this leaves open: a tone match needs a picture that says what tone the stream should have, and after a change of scene no kept
picture says it (the first picture is another scene; earlier frames of the same scene already carry the drift). A remedy for such a
stream needs another idea than a match to a stored picture's numbers, with its own rule written first.
Files: tt-project/t1244/ in the project root (RULE-1244.txt, drive_t1244.py, cpu1244.py, cpu1244.txt, cpu1244.json, rows1244.py,
rows-1244.txt, after1244.py, after1244.txt, sweep1244.py, sweep1244.txt); copies of the rule and the row files in t1244/ here.
