# Task 1738, speed rows of the device pair (Flash first+last 10 s 1344x768, 6 forwards, same noise)

Job t1738kpair21-080907 on yyz2-d30u08, 00:09 to 00:15 PST 12-13, one job, one model load, both arms in it.
Tree HEAD printed by the job into every row: 94b7a8b198b3 (the push head b81e9c0ca24f differs from it by comments only).
Build on the box: a29b7b89691c, both arms (the head's own build key is 7521c0d87053; accepted by the coordinator at 00:05 PST).
base = the parent's behaviour (79872 reads the block table without its floor); head = 79872 reads it with the floor.
Every timed row: kernel builds 0, not first of its kind in the process (an untimed warm-up clip ran before each arm).

| clip | rung | rows | s a clip | steady forward s | first step s | denoise s | encoder s | VAE encode s | after denoise s | host load 1 min |
|---|---|---|---|---|---|---|---|---|---|---|
| base, served-length prompt, seed 42 | 79872 | 77925 | 16.42 | 2.424 | 2.56 | 14.70 | 0.03 | 0.16 | 1.44 | 8.5 |
| base, served-length prompt, seed 43 | 79872 | 77925 | 16.41 | 2.423 | 2.57 | 14.70 | 0.02 | 0.16 | 1.45 | 7.8 |
| base, served-length prompt, seed 44 | 79872 | 77925 | 16.42 | 2.423 | 2.58 | 14.72 | 0.02 | 0.16 | 1.46 | 9.6 |
| head, served-length prompt, seed 42 | 79872 | 77925 | 15.51 | 2.269 | 2.40 | 13.76 | 0.02 | 0.16 | 1.46 | 9.1 |
| head, served-length prompt, seed 43 | 79872 | 77925 | 15.47 | 2.267 | 2.40 | 13.75 | 0.02 | 0.16 | 1.45 | 8.1 |
| head, served-length prompt, seed 44 | 79872 | 77925 | 15.87 | 2.270 | 2.41 | 13.78 | 0.40 | 0.16 | 1.46 | 10.2 |
| head, short prompt, seed 44 | 77824 | 77690 | 14.89 | 2.129 | 2.19 | 12.84 | 0.38 | 0.16 | 1.44 | 10.2 |
| base, short prompt, seed 44 | 77824 | 77690 | 14.70 | 2.155 | 2.22 | 13.02 | 0.02 | 0.16 | 1.45 | 11.2 |
| head, portrait 768x1344, seed 44 | 79872 | 77925 | 17.64 | 2.427 | 2.57 | 14.72 | 0.40 | 0.16 | 2.23 | 8.4 |
| base, portrait 768x1344, seed 44 | 79872 | 77925 | 17.28 | 2.431 | 2.57 | 14.74 | 0.02 | 0.16 | 2.22 | 6.3 |

seed 42: head 15.51 s against base 16.42 s: 0.92 s faster a clip (denoise 0.94 s less; encoder -0.01 s).
seed 43: head 15.47 s against base 16.41 s: 0.94 s faster a clip (denoise 0.95 s less; encoder -0.00 s).
seed 44: head 15.87 s against base 16.42 s: 0.54 s faster a clip (denoise 0.95 s less; encoder +0.38 s).
Seed 44's head clip encoded its prompt again (0.40 s; 0.02 s from the prompt cache on the other five clips): its clip gain reads 0.54 s where its denoise gain is 0.95 s.

reconcile (head, seed 42): per-step x steps + stages = whole clip: first step 2.40 s + 2.269 s x 5 forwards = 13.74 s of steps; stages: encoder 0.02, VAE encode 0.16, after denoise (sound, VAE decode, export) 1.46 s; sum 15.38 s; whole clip 15.51 s; residue 0.13 s = host time between the stages (request set-up, the gap between encoder and VAE encode, the end of denoise after the last step).
reconcile (base, seed 42): per-step x steps + stages = whole clip: first step 2.56 s + 2.424 s x 5 forwards = 14.68 s of steps; stages: encoder 0.03, VAE encode 0.16, after denoise (sound, VAE decode, export) 1.44 s; sum 16.32 s; whole clip 16.42 s; residue 0.10 s = host time between the stages (request set-up, the gap between encoder and VAE encode, the end of denoise after the last step).

bytes, short prompt at 77824: head EQUAL to base (latent 4f8fb198efee2097, frames 1130b80fcce284ad, sound e72f3fe53ece761c): the lanes' twin of trees with a3bcb6465a02 (latent 4f8fb198efee2097, frames 1130b80fcce284ad, sound e72f3fe53ece761c).
bytes, portrait 768x1344 at 79872 (the guard: no floor there): head EQUAL to base (latent 2a06c41ce228fc91, frames b78e196f35e3771c, sound 3ca8f841ea201f19); steady forward 2.427 against 2.431 s.

gap: clip time against the target (8.0 s for the Flash 10 s clip): the head's first+last clip takes 15.47 to 15.87 s, so 7.5 to 7.9 s are left. Open cuts (the ranked table of task 1713, /home/smarton/fasth3/data/t1713/RANKED.md): the author's SOL setting, 3.85 s a clip measured on first+last seed 44 (picture lines with task 1736); a prompt that packs to 77824 instead of 79872, 0.6 to 0.8 s measured here (14.70 to 14.89 s; serving's choice); the prompt encode of 0.4 s when the prompt is not in the cache (measured here, seed 44). The cuts at 1/2 size, 4 forwards, VSA and Sol sparse attention missed their picture lines there. The gap left after the open cuts: about 3 s, with no cut on the list for it.
