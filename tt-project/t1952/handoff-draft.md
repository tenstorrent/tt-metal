<!-- Text for chat c3897f6 (the user's own chat: no AI tag). The first version (run 7869) was posted at 04:52 PST with the stamp 04:55 PST in its text; this is the version corrected by the fix round after review run 7876 (run 7888). The list of corrections is at the end. -->
Voice bug, task #1952, 12-16, corrected at 05:33 PST after its review (first version: posted 04:52 PST, its text stamped 04:55 PST): no arm passes the line written first (streamer scene at 0.30 or more on 3 of 3 seeds, wrong voice under 0.20). Nothing landed and there is no switch. Below are the rows and the options for your decision. ErosMax fast, voice B, 10 s 1344x768, first + last pictures, seeds 42 / 43 / 44, similarity to the reference voice.

**1. Cause check.** The authors' codes weight the reference voice the way our tree does, so there is no strength setting to fix. The served hybrid file holds no reference-trained base; the card's ref2va file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, 40.2 GB) is the authors' reference-trained base merged with it. One difference was found and tested: our tree pads the voice with zeros to 604 hops before the encode, the authors' codes encode it at its own length. With the voice encoded at its own length (yyz2-c21u08 jobs 243 and 246) the two lost scenes stay lost, the streamer scene (arm sn) at 0.10 or less and the described-speaker scene (arm sdn-af) at 0.14 or less, and the plain control scene (arm won-af) keeps the voice (0.536 / 0.529 / 0.495), so the pad is not the cause. The two-pass workflows the card links (LokkenJP, read from their .json files) give the voice no noise level, guidance or strength input either: 8 forwards 'simple' + 3 at denoise 0.3, LCM, shifts 12 / 3 as ours, sound from the first pass. Their own notes say: 'Audio references work; reliable voice cloning is not established.' The only strength control in them is a third-party add-on (RefMods: saved reference bundles with a strength and a copy count), off by default and not in the authors' code.

**2. The card's file against the served hybrid, split as serving sends it.** Card's file: blx04 job 013, all three rows. Hybrid: the streamer and plain rows are from the same job 013 (same noise, same box); its described-speaker row is from yyz2-c21u08 job 243 (same seeds), so that one pair is across two boxes. The hybrid's plain row reads the same in both jobs (0.543 / 0.556 / 0.520).

| scene | hybrid (served) | card's ref2va file |
|---|---|---|
| streamer (prompt with acting and voice words) | 0.100 / 0.016 / 0.047 | 0.134 / 0.071 / 0.064 |
| woman, prompt describes the speaker | 0.023 / 0.142 / 0.087 (job 243, yyz2-c21u08) | 0.087 / 0.245 / 0.226 |
| woman, plain prompt (control) | 0.543 / 0.556 / 0.520 | 0.691 / 0.696 / 0.670 |

So the card's file also lifts the plain control (mean 0.540 to 0.686) and the described-speaker scene (0.084 to 0.186), but the streamer scene stays lost on both. One pass, card's file (job 011): streamer 0.097 / 0.068 / 0.044 at 8 forwards and 0.093 / 0.016 / 0.045 at 4; described speaker 0.351 / 0.176 / 0.436 at 8 (2 of 3 over 0.30) and 0.173 / 0.082 / 0.362 at 4; plain 0.707 / 0.720 / 0.777 at 8. On the hybrid 8 forwards gain nothing (0.088 or less).

**3. Picture: motion, not a softer picture.** I withdraw 'softer' for the card's file. Its whole-frame sharpness at frame 24 is lower as measured (0.63-0.69 of the start picture against 0.88-0.94), but on all three seeds, in the split and in one pass of 4 forwards, that is because its arms already move at frame 24 (motion blur on sleeves and hands) where the hybrid still holds the start pose. Face, hair, eyes and teeth are equally sharp on both at frames 24 and 120, and frame 230 is equal. This matches your agent's seed 42 read. Face-window sharpness on the raw export, as a share of the clip's own frame 0 (hybrid / card's file):

| form, seed | frame 24 | frame 120 | frame 230 | read by eye |
|---|---|---|---|---|
| split, 42 | 0.92 / 1.01 | 0.93 / 0.96 | 1.19 / 1.17 | motion |
| split, 43 | 0.98 / 1.02 | 0.81 / 0.98 | 1.20 / 1.19 | motion |
| split, 44 | 0.93 / 0.94 | 0.86 / 0.83 | 1.26 / 1.23 | motion |
| one pass 4, 42 | 0.93 / 1.01 | 0.85 / 0.93 | 1.16 / 1.26 | motion |
| one pass 4, 43 | 0.90 / 0.98 | 0.87 / 0.90 | 1.15 / 1.19 | motion |
| one pass 4, 44 | 0.97 / 1.01 | 0.83 / 0.86 | 1.24 / 1.20 | motion |

Sheet (hybrid left, card's file right, seeds 42-44): /home/smarton/fasth3/private/voice-ref2va-motion-or-blur/index.html, with read.txt and table.txt beside it. Limits: one scene and one voice; the card's file's lower still-pixel flicker and its 2 grey levels at frame 24 were not separated from the pose change. Luma lines are read on raw clips; the serving host corrects them for users.

**4. Sound, seconds, word errors.** The card's file is about 3 dB quieter (split -24.0 to -25.3 dBFS against -20.8 to -24.0), no clipping. Seconds a clip in the split 8.8-10.3 against 8.9-10.1. The two files load in the same time: the card's file read 33.5 s (job 011) and 46.7 s (job 013), the hybrid 46.4 s and 34.5 s, each in a process of its own with the card's file first. The 13 s swing is between loads on a shared host, not between files; the first version's 'load 46.7 s against 34.5 s' was job 013's pair alone and is withdrawn as a cost.
Word errors (speech recogniser on each clip's sound, share of the line's words wrong, seeds 42 / 43 / 44, hybrid against the card's file; rows in /home/smarton/fasth3/data/t1952/out/wer-rows.txt): the line is said in full on every clip of both files.

| scene, form | hybrid (served) | card's ref2va file |
|---|---|---|
| streamer, split | 0 / 0 / 0 | 0 / 0 / 0 |
| streamer, one pass 4 | 0 / 0 / 0 | 0.2 / 0.2 / 0 |
| streamer, one pass 8 | 0.1 / 0 / 0 | 0.1 / 0 / 0 |
| described speaker, split | 0 / 0 / 0 | 0 / 0.2 / 0 |
| described speaker, one pass 4 | 0 / 0 / 0.1 | 0 / 0 / 0.2 |
| described speaker, one pass 8 | 0 / 0 / 0.1 | 0.2 / 0 / 0.2 |
| plain (control), split | 0 / 0.64 / 0 | 0.73 / 0.91 / 0 |
| plain (control), one pass 8 | not rendered | 0 / 0 / 0.27 |

The 0.1 and 0.2 are the recogniser's spelling ('going to' for 'gonna', 'know' for 'no') or one added word, not missing words. The plain scene is different: the line is complete, but extra words come before it. On the card's file they echo the reference sample's own text (voice B says 'Hay fever, a heart trouble caused by falling in love with a grass widow'): 'Have you passed with an infertile final fever?' (split, seed 42), half the line, 'board refer full', then the whole line (split, seed 43), 'Lass fever. Hey.' (one pass 8, seed 44). The hybrid adds 'That is as though one had a' on seed 43. So against 'word errors not worse' the card's file is worse on the plain scene in the split (mean 0.55 against 0.21; extra words on 2 of 3 seeds against 1 of 3): it follows the voice more and also carries the sample's words over more often. Three seeds, one voice, one line; that the extra words come from the sample is my read of the transcripts, not a separate test.

**5. Options.**

| option | gain | cost |
|---|---|---|
| A. Serve the card's ref2va file for voice jobs | plain 0.540 to 0.686, described speaker 0.084 to 0.186; streamer still lost | 40.2 GB file + 41.5 GB cache (80 s build, 227 s first create); same seconds a clip; 3 dB quieter; picture not softer, arms start moving earlier. Serving's name v1tva gets none of the ErosMax fast defaults (the tree keys them by the stem v1t): a link named v1t.safetensors in its own folder works today, or a small tree change adds the stem (CPU test, one device run) |
| B. 8 forwards in one pass for voice jobs, card's file | described speaker 2 of 3 seeds over 0.30 against 1 of 3 | 18.2-18.9 s a clip against 10.0-10.4 s; streamer still lost |
| C. Prompt side | acting or voice sentences beat the reference in every form on both files | no seconds, but it changes or flags what users wrote; serving adds and strips no voice words today |
| D. Authors' code on CPU for the streamer scene | says whether the model itself loses that voice | 8+ h a clip; not started. The owner's agent (message id 6580) skips option D unless A and C both fail |
| Long prompt, seed spread (one pass, 4 forwards, hybrid; the first version called it 'plain prompt') | the plain woman scene with its short prompt reads 0.45-0.52 on seeds 42-44 at 6 and 8 forwards (task #1946) and 0.543 / 0.556 / 0.520 in the split (job 013) | with the 500-word long prompt (the driver of tasks #1949 and #1956 sends it) it does not hold on every seed. Six seeds, voice shifted in time per clip (task #1949): 0.370 / 0.278 / 0.437 / 0.504 / 0.239 / 0.538, 4 of 6 at 0.30 or more. The two weak seeds with the voice as recorded (task #1956): 0.174 (seed 43) and 0.118-0.124 (seed 46), 0 of 2, wrong voice 0.016-0.085 |

**What the seed-spread row says (corrected).** It is a long-prompt row (the coordinator's correction of 05:09 PST): the six seeds of task #1949 and the two weak seeds of task #1956 were rendered with the 500-word prompt, not with the plain two-sentence one. So '4 of 6 seeds pass' counts long-prompt clips, and these rows do not show that a prompt-side fix alone would leave some jobs under the 0.30 line; I withdraw that sentence. With the short plain prompt every seed on record passes: seeds 42-44 at 6 and 8 forwards (task #1946, 0.45-0.52) and in the split (0.52-0.56), and task #1959 found that the prompt text moves seed 43 (same noise, 8 forwards: 0.46 short against 0.16 long). No record holds the short prompt at one pass of 4 forwards on seeds 43 and 46.

The short seed-spread job the first version proposed is withdrawn from this task (update of 05:12 PST): none was built or sent, and there are no s4x-f4 / f8 cells. The prompt question runs as task #1964 (short against long prompt on seeds 43, 46, 44).

**My pick.** None of A to C fixes the case that was reported (a prompt with acting or voice words), so I would not change serving on these rows. Task #1964's rows say whether prompt length or the prompt's sound sentences cost the voice; A against C is decided on them. A is worth its 82 GB only if you want the stronger voice on plain and described-speaker prompts and accept the sample's words leaking in more often.

I sent sulphur the rows and the load route only, and a correction dropping 'softer' (notes 38011330d069574f and 7ddd74e3241c26a2); no recommendation to serve the file. The card's file and its cache stay on blx04 in /home/smarton/fasth3/data/t1952 (82 GB) until you decide; task #1964 reads them, read only.

**Corrected after the review (run 7876).** (a) load seconds are not a cost of the card's file (section 4); (b) the hybrid's described-speaker row is from another box (section 2); (c) the zero-pad difference and its test, and (d) the card's linked workflows, are in section 1; (e) option D is skipped unless A and C both fail; (f) the seed-spread row is a long-prompt row and its job is withdrawn; (g) this task's kit on yyz2-c21u08 is removed, a copy is on blx04.
