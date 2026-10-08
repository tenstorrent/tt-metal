# t272 — neighborhood_sdpa: key the program on the L1 limit that sizes the K/V ring

Fix: cae4b52657d (on b1ca9870f09 = origin/ttp/t48-ltx25-integrated). The factory's ring-mode choice reads
`kv_ring_l1_end()` (lowest occupied compute L1 address, else L1 size); compute_program_hash now hashes the same
value when the ring is requested. The mode is a pure function of hashed inputs; today's choice is unchanged by
construction (same expression). Test: test_program_cache_keys_on_compile_time_inputs gets an L1-buffer step
(new entry with a buffer in L1, back to the old entry once it is freed); expected entries ...,6,7,7.

## Device evidence (blx01 = g15blx01, driver started 2026-10-08 09:34 UTC, pgid 1092466)
Driver /var/tmp/fasth3/t272/drv/driver272.sh (copy in tmp/t272/), log drv/driver.log, marker drv/driver.marker
("T272_DRIVER_DONE stage=done rc=0 jobs=P:.. T:.. D:.."). Build dir /var/tmp/fasth3/t272/b (worktree of t48).
1. build at b1ca9870f09 -> job P: new test file on the old build, expect PRE_FIX_RC=1 at the new L1 step only
   (entries [0,1,2,3,3,4,5,6,6,6]); the earlier steps passing = first run of b1ca987 with the ring on.
2. build at cae4b52657d -> job T: test must pass. Log greps the "kv ring: mode=" lines.
3. job D: default DiffVAE decode seed 0: md5 must be 13802b012e19cf652be8d9c88cdd9316, ~3.1 s.

## Next step on wake
Read driver.log (job ids, P/T/D, MD5, ring-mode lines, DROP lines). Check outP/run.log fails at the `entries ==`
assert with the last two values 6,6 (not a crash). Then: land cae4b52657d via a -land branch off
origin/ttp/t48-ltx25-integrated + `ttp push --detach`; `ttp push --own --detach` for notes; remove
/var/tmp/fasth3/t272/b (`git -C /var/tmp/fasth3/t48 worktree remove --force /var/tmp/fasth3/t272/b`).
