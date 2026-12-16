# Task 1956 notes (run 7855, 2026-12-16, times PST)

## Part A: sulphur's hang question (o996) - done 04:08
- Answer: the 12-14 hang is NOT fixed in served tree 54bc1bd94258. Fix: commit 5b8e5dee0004 (task 1891), in c43101b15110.
- Sent as note b725db21c1962afd (delivered); text in reply-hang.txt. Chat c3897f6 has it (04:12).
- Ack asked of sulphur in the same thread: note 3ea12cfffb84b45c (delivered 04:13). Obligation o1004, milestone sulphur-ack, due 04:45.
- No hang job run: records settle it (3 of 3 hung before, 18 of 18 passed after the fix on serving's device set).

## Part B: shifted-voice check - job and measure done 04:20
- Broker job 260 on yyz2-c21u08 (tag sv1, tree c43101b15110), rc 0, 124 s. Split key 1 (audio_t_shard True).
- ErosMax fast, 10 s 1344x768, first + last, one pass, 4 forwards, plain prompt; per seed same pictures (offset 16*n px) and noise.
- Rolled voice shas equal task 1949's (a12dba040804 seed 43, b8c05c54da53 seed 46).
- Rows (ECAPA on yyz2-c31u02, label e1956a; sB = sent voice, sA = wrong voice):

| clip | voice | sB | sA | sB whole | peak | clip share | rms dBFS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed 43 | unshifted | 0.174 | 0.085 | 0.262 | 0.869 | 0 | -19.3 |
| seed 43 | rolled 3 s | 0.278 | 0.046 | 0.278 | 0.759 | 0 | -19.6 |
| seed 46 | unshifted | 0.124 | 0.069 | 0.093 | 0.784 | 0 | -19.7 |
| seed 46 | rolled 6 s | 0.239 | 0.084 | 0.246 | 0.776 | 0 | -19.5 |

- Task 1949's rows for the rolled voice: 0.278 / 0.239. Reproduced to three digits.
- Verdict: the shift is not the cause. The unshifted voice reads lower on both seeds. The weak rows follow the seed
  (with its picture offset, which this driver ties to the seed) at 4 forwards.
- Local copies: /home/smarton/fasth3/data/t1956/c21/{out,jobs}, /home/smarton/fasth3/data/t1956/spk/.

## Left
- ROWS shifted voice note; sulphur ack note and o1004 receipt; remove /mnt/raid/smarton/fasth3-c21u08/t1956 on
  yyz2-c21u08 and close ledger entry 10987; box-hours row for job 260; result.json with the chat message.
- Order 6556 (task 1952) changes nothing here.
