# Task 1905: reference voice on the no-person scene, pictures apart from the prompt (ErosMax as served, 2 seeds)

no_push: test clips, scores and table rows only.

## Plan (09:40 PST 12-14)
One broker job on yyz2-d30u08, tag `v1`, budget 570 s, one ErosMax load (v1t, comfy_pruned, 8 dense forwards, ref2va,
first + last picture, 10 s 1344x768), voice male3, 8 clips in this order (the plain twins of seed 43 last):
- arm (a): the owl pictures (task 1900's ex1) + a prompt that keeps the owl scene, has the owl keep its beak closed and
  has a man say the man's line off screen in a calm voice. `kit/in/owl/`.
- arm (b): the man's prompt (private/voice-ref/set/prompt.txt) + start and last pictures of an empty room. `kit/in/room/`.
  The pictures are cut from our own generated clip tt-project/baselines/t19/conv_gen0.mp4 (frames at 2.67 s and 2.75 s,
  the part right of the man, x 1335-1920, mirrored to 16:9 and scaled to 1344x768): a soft purple studio wall with LED
  strips, a lamp and a window; no person, no mascot, no user data.
- tags: a-s42-male3, b-s42-male3, a-s43-male3, b-s43-male3, a-s42-plain, b-s42-plain, a-s43-plain, b-s43-plain.

Files: drive1905.py, box/r1905.sh, plan-eros.json, stage1905.sh (kit -> box), chain1905.sh (gate, send, fetch, score),
rows1905.py (prep, table). Data: /home/smarton/fasth3/data/t1905 (ledger 10519 on blx04).

Gate (message id 5963): the chain sends only when no job of tasks 1891, 1895, 1901, 1903 runs or waits at the broker.

## State
- 09:35 PST: broker idle (nothing runs or waits). Kit written.

## Next step
See the last lines of this file.
