# Task 1487: ErosMax two passes, per-clip chroma ramp trim (form pr with a bound)

Run 5513 (12-07 23:38 PST start).

## Done
- Step 1 rule: addendum "2026-12-07 23:45 PST (task 1487, cell ramp-guard ...)" appended to
  /home/smarton/fasth3/private/erosmax-colour/RULE.txt before any clip was opened (bound 0.93-1.00 at frame 8,
  lines G-a to G-e, clips G1 pan ex2 s44/42/43, G2 pan 12-04 render, G3 owl ex1 s44, H hedgehog, stand-ins S1 face
  text and S2 motion text; no face or fast-motion start-picture clip is at hand).

## Where things are
- 1482's reference scripts (read only): tt-project/worktrees/t1482/tt-project/t1482 (ramp1482.py, ramplut1482.py,
  rule1449.py, sat1449.py, motionrows1482.py), commit e75ff0db8240.
- My drivers: tt-project/t1487/ in this worktree. Results: /home/smarton/fasth3/private/erosmax-colour/t1487/.
  Frames (removed after each clip): /home/smarton/fasth3/data/t1487/.

## Next step
- Run tt-project/t1487/guard1487.sh through fasth3-cpu, read crops and difference videos first, then the numbers,
  post `ROWS erosmax-colour ramp-guard`. Miss: no code, hand back with a pick. Pass: step 2 (build).
