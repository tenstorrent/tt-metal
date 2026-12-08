# Task 1482 notes (ErosMax two passes: colour gain, levers left; fast pan clip with const)

## Done
- 21:46-22:00 PST 12-07: capped reads of task 1449's record; update of 21:53 PST acked (sulphur's hold on blx04
  until 02:37 PST 12-08 at the latest: no device wait in a model run; chain retries each minute on exit 75).
- 22:05 PST 12-07: dated addendum in /home/smarton/fasth3/private/erosmax-colour/RULE.txt (lever A forms ps/pg with
  the base a0, lever B arms 2r/2h/2j, the fast stream cell's lines). The rule above it is unchanged.
- tt-project/t1482/: trim1482.py (lever A), levera.sh (wrapper), rule1449.py + sat1449.py (1449's row scripts, copied
  unchanged from its local branch at b531da7f5201's notes commits).

## Lever A (CPU only)
- Run: `ttp detach levera -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1482/levera.sh`
  (blx04 through fasth3-cpu at nice 19: the route to the Beanfield hosts is down tonight).
- Rows land in /home/smarton/fasth3/private/erosmax-colour/t1482/{rows,clips,stills}; frames under
  /home/smarton/fasth3/data/t1482/trim are removed by the wrapper after each clip.
- Then: `T1449_X=.../private/erosmax-colour/t1482 python -I tt-project/t1482/rule1449.py table A0=PS ...` and
  `motion`; read the crop sheets and the difference videos before the numbers; post `ROWS erosmax-colour pixel-trim`.

## Lever B + fast pan (one blx04 job, not yet built)
- Tokens: required ex4s-10-f8-2r-s44, ex4s-10-f8-2h-s44, ex4s-10-f8-2j-s44, ex2fl-10-f3r1-2e-s44, ex2fl-10-f3r1-ec-s44;
  optional in this order ex4s-10-f8-2r-s42, ex4s-10-f8-2r-s43, ex4s-10-f8-2h-s42. Label v1th on tree-b531da7f5201.
- Driver: 1449's drive_t1449.py (copy at /tmp/t1482-drive1449.py) with arms 2r (sampler flipped to euler in the
  hand-off hook), 2h (denoise 0.35), 2j (denoise 0.45). Frames folder needs ex2-last.png (t1227..t1472 have it).
- Before submit: CPU start proof, device-lint.sh, chain with chain_job, `ttp detach ... --idle-ok`.

## Next step
See the last line of this file's log below.

## Log
- 22:03 PST: scripts written, lever A about to start.
