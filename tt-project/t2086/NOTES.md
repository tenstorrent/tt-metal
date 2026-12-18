# Task 2086: Flash + reference voice, where it is lost (notes of run 8505)

State 17:52 PST 12-17. Nobody listened; a recognizer's text judges no word.

## Done
- Step 1 baseline note posted 17:46 PST (authors' CPU Flash man clip 0.59, 109 Hz; HyperFlow 8 on task 1785's request 0.76 / 0.68 / 0.70; floors -0.14 to -0.05).
- Step 2 records (subagent sweep, 17:50 PST). Measure: ECAPA cosine to voice.wav (measure1735; task 2073's reader uses the same model).
  - MAN scene, one-speaker prompt, Flash holds the voice in every form:
    plain picture + voice 0.52 / 0.58 / 0.56 (task 1808 a2, tree b5fe2096ada7), 0.52-0.59 (task 2003), 0.52 / 0.55 / 0.67 (task 2011 job 228);
    first + voice 0.53 / 0.56 / 0.58 (task 1808 b);
    first + last + voice 0.61 / 0.59 / 0.51 (task 1793), 0.63 / 0.57 / 0.60 / 0.60 (task 2052 job 305, tree 71c1d1345173), 0.65 / 0.54 / 0.49 dense (task 2064 job 428);
    authors' CPU, plain picture + voice, seed 42: 0.59.
  - HEDGEHOG scene: lost in every form: two-speaker prompt plain / first / last / first + last / plain + first + last: -0.01 / -0.03 / 0.15 / 0.02 / 0.07 (task 2073 job 461); 8 forwards 0.04; own-length voice 0.06; one-speaker prompt first + last + voice 0.02 / 0.06 / 0.06 and 0.06 (task 2082 job 491).
  - Not on record: hedgehog plain picture + voice with a one-speaker prompt; any text + voice clip (tree and authors' CLI refuse a voice with no picture); man-scene no-voice floor (to check).
- Step 3 authors' side (subagent): CLI refuses --reference with --image (cli.py:208-209): first + last + voice is our form. README promises nothing on voice likeness. Reference audio t = r = 1, never noised (schedule.py:70, 85); pictures and keyframes t = r = max(video t, keyframe_noise_aug) (blocks.py:101). 6-step grid 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0 = ours (pipeline_minimax_h3_flash.py FLASH_SIGMA_GRIDS); shifts video 12, audio 3 = ours (pipeline_minimax_h3.py:241-242). No CFG, one forward per step. ref2va and fl2va are different checkpoints; no reference-role embedding.
  - Our known differences: voice zero-padded to 604 hops (key MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1 gives the authors' length; tried on hedgehog: no help); picture reference kept at clip size ("match") where diffusers scales to 2048 short edge (plain pictures only; man scene holds the voice either way).

## Reading so far
The title is too wide: Flash holds the voice on the man scene in job 432's exact form (first + last + voice). It is lost on the hedgehog scene only. Open: pictures or prompt (cartoon scene), and the man-scene floor.

## Next
1. Man-scene floor from records (no-voice or other-voice man clip read against voice.wav).
2. FIRST note.
3. One blx04 job (kit copy of /home/smarton/fasth3/data/t2082/kit -> tt-project/t2086/, names 2086): seed 42, 2x2 on the authors' supported form (plain picture + voice): man or hedgehog picture x man or hedgehog one-speaker prompt; plus control J (job 432's request, frames sha 3531904d5342147f) and man first + last + voice.
4. Read with tt-project/t2082/scratch/sound2082.sh pattern (reader on yyz2-c31u02), ROWS note, obligation receipt, result.json.

## 17:56 PST add
- Man-scene floor (no voice reference, read against voice.wav): first + last no voice 0.130 / -0.081 / 0.042 (task 1793); prompt only -0.129 / 0.026 / -0.027, prompt + start picture 0.028 / -0.042 / 0.032 (task 1808); text only -0.13 / -0.04 (task 2003). So 0.5-0.65 on the man scene is a real hold.
- Job 491 timing: 17.1-17.2 s a clip, warm 45 s, about 198 s for 5 clips + warm.
- Updates: o1133 milestones flash-voice-route-first (19:15 PST) and flash-voice-route-rows (20:30 PST); blx04 reason text given at 17:45 PST (in chain2082.sh already).
- Next: FIRST note + obligation receipt; then kit copy -> tt-project/t2086/ and one job (arms J, M-fl, PM-m, PH-k, PM-k, PH-m).
