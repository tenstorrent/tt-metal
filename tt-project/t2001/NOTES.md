# Task 2001: the mallow clip on seven arms, sound kept (user message id 6753)

State at 12:50 PST 12-16 (run 8054).

## Done
- Scene (12:28 PST, FIRST note posted): Momo is not this catgirl. Inputs rebuilt from `relayer-momo/mallow/src/sand-slack.mp4`:
  `/home/smarton/fasth3/data/t2001/in/{first.png,last.png,prompt.txt}` (same picture at both ends, 1344x768, frame 0 of
  the source cropped and scaled; benign beat only). Seed 42, 243 frames, 24 fps.
  Spoken line: "Here is something I've never admitted on stream: I can't function without strawberry milk!"
- Trees: `/home/smarton/fasth3/data/t2001/trees/d9b4f57fe8db` (fix head; arms fixed, bad) and `trees/c3aa12b56948`
  (serve line; arms q4, lx4, hf8, full50). Both use build `/home/smarton/fasth3/data/builds/91b739f8f40b`.
- Weight cache `/home/smarton/fasth3/data/t2001/dit_cache/minimax-h3`: 12 symlinks to t1981's entries and to t1372's two
  folded adapter entries (LightX2V fl2v 4-step, HyperFlow 8-step). New entries land in my folder.
- Kit here: drive2001.py, run2001.sh, chain2001.sh, blx04-submit.sh (template copy), env2001.yaml, unset.inc.
  Staged copy: `/home/smarton/fasth3/data/t2001/job/`.

## Arms
| arm | model | selector:arm | keys |
| bad | ErosMax fast (v1t), 3 small + 1 full | v1t:bad | recipe + MINIMAX_H3_REFINE_SOUND=off, tree d9b4f57fe8db |
| fixed | same | v1t:fixed | recipe default, tree d9b4f57fe8db |
| first-render-model | old 10Eros (q7a), assumed | q7a:q4 | 4 forwards one pass, tree c3aa12b56948 |
| lightx2v4 | base + fl2v adapter | lx:lx4 | Turbo pipeline, shift 6 |
| hyperflow8 | base + HyperFlow adapter | hf:hf8 | Turbo pipeline, shifts 12 / 3 |
| h3-full-50 | base | base:full50 | 50 steps, STEP_CACHE=0 |
| console | TT Console | (one request) | route still to read |

## Next step
1. `ttp detach t2001-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2001/job/chain2001.sh`
   (jobs J1, J2, J3; outputs in `/home/smarton/fasth3/data/t2001/out/<model>/`; `chain.done` at the end).
2. read2001.py + stage-read2001.sh (task 1981's reader with this scene's line), pic2001.py (L, R, mid, side: waveform
   and spectrogram, same scales), the Console request.
3. Deliver to `/home/smarton/relayer-momo/mallow/` (ledger #11198): mp4, wav, png, ROWS.txt, INDEX.txt;
   notes `ROWS mallow a/b`, `ROWS mallow all`; `ttp obligation progress/receipt o1078`.
