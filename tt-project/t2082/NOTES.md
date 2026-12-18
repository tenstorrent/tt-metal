# Task 2082 notes (hedgehog first + last + voice: which request input loses the voice on HyperFlow 8)

State at 16:38 PST 12-17 (run 8494).

## Done
- Kit: driveS2082.py (made by scratch/mkdrive.py from ../t2080/driveA2080.py), jobS2082.sh (scratch/mkjob.py from
  ../t2080/jobA2080.sh), blx04-submit.sh, env2082.yaml, job-s1.spec, chain2082.sh. Copies in /home/smarton/fasth3/data/t2082/kit.
- Inputs in /home/smarton/fasth3/data/t2082/in (ex4-first.png, ex4-last.png, prompt-1785.txt, voiceA.wav, voice-m6p4.wav = voice.wav x 0.47863).
- Arms (driver's ARMS table): J = job 432's request; K = task 1785's; P, L, V, E = job 432's with one input swapped
  (prompt, level -6.4 dB, voice file A, pictures); Kp, Kl, Ke = task 1785's with one input swapped to job 432's.
- Job 1 (spec job-s1.spec, 15 clips, 570 s budget) sent 16:35 PST through `ttp detach chain2082-s1`; the broker's
  users-first check refuses it while another owner's job waits; the chain retries every 90 s (60 tries).
  rc file: tt-project/state/runs/8494/chain2082-s1.rc ; chain log: /home/smarton/fasth3/data/t2082/kit/chain2082.log
  output: /home/smarton/fasth3/data/t2082/out/s1/{rows.jsonl,frames/*.yuv,sound/*-raw.wav}

## Next
1. low-files read (CPU only): task 1785's served HyperFlow 8 file and /home/smarton/chat-run/master-1217/console/hh/s42.mp4
   (read only): crops at frames 15-19 and 32-36 for rail (1190,1326,219,261) and reel (620,681,428,462), ffprobe settings.
2. After job 1: rows.jsonl (K frames sha against task 1785's ada344c9..., J against job 478's e2b5995f97d0), sound rows
   with task 2073's reader on yyz2-c31u02 (as ../t2080/scratch/sound2080.sh), 17-frame rows with ../t2080/scratch/phase17.py,
   then `ttp note "FIRST: ..."`.
3. Job 3: Flash ref2va_bf16 dense with the restoring swap (seeds 42-44) + unchanged control seed 42 (frames sha 3531904d5342147f).
4. ROWS note, obligation o1133 progress + receipt (milestone voice-factor-rows), result.json (message key = chat text, no_push).
