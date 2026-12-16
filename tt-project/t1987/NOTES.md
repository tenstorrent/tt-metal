# Task 1987: serve line c43101b15110 -> c3aa12b56948 (ltx-rt tip)

State 10:46 PST 12-16 (run 8002). Steps 1-2 done (evidence below). Steps 3-6 open:
3 off keys + hand-over points, 4 edit /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
(backup .bak-1216-t1987 first; temp file renamed over it) and run fasth3-serve-stale,
5 one note to sulphur, 6 `ttp note "ROWS serve line ..."`, then result.json with the chat message.

Orders on top of the spec: 10:32 PST update (task 1983's review passed on f6dbe2c9caac; the
start + last cell is about 5.6 s over 8.0 s, not 5.87 s as sulphur's note a1bdc40ea793a6bf says);
10:36 PST update (owner's agent, message id 6701: 'go, no hold. Moving the serve line to
c3aa12b56948 is fine.'; add the verbatim line 'I look at them before sulphur's fleet move, the
same way I looked at the start + last pair.' to the note; 'them' = blx04 job 116's start-picture
and text clips, device step on and off, seed 42, going to /home/smarton/relayer-momo/fl10b/ by task 1988).

## 19 commits over c43101b15110 (oldest first)

| sha | what | task | review | device evidence | background / identity |
|---|---|---|---|---|---|
| 0925f0ad3ad6 | MINIMAX_H3_PROMPT_KEYFRAMES=0 leaves a reference job's anchored pictures out of its prompt | sulphur 11397 | sulphur 11399: changes_needed (code had no blocking finding; waits on its f302 device proof) | sulphur's own proof not passed at 09:58 PST; every FastH3 job since ran over it | by code: no change unless a ref2va request carries =0; serving sends 1 on reference jobs (ltx_server/h3.py:949) |
| 408bea6357c3 | one reader for that key's value check (other than 0/1 raises) | sulphur 11397 | same | same | same |
| 30858a50f7c5 | LCM step noise drawn beside the forward (no key) | 1954 | run 7891 pass, checks 4 of 4 | blx04 A/B 8.483 -> 8.448 s | byte-identical 6 of 6 |
| bf22c029ac1b | short reference at 8192 condition rows; off MINIMAX_H3_CONDITION_SHORT_ROWS=0 | 1957 | run 7883 pass | blx04 job 022: set-up 0.213 -> 0.108 s | 7 of 7 byte-equal; open point closed by task 1967 (job 039: late long reference binds the big buffer, 37 % free) |
| 7e0d7e11c5af | tests only | 1957 | same | - | - |
| a4828ebf596f | start noise + low-res rows on a host thread (no switch) | 1962 | run 7891 pass | blx04 job 030: 8.711 -> 8.574 s | byte-identical 6 of 6 |
| d2770f22abba | MINIMAX_H3_LCM_DEVICE_STEP=1, off by default here | 1965 | run 7909 pass | blx04 jobs a1, a2 (a2 exact head): 8.527 -> 8.216 s | off byte-identical; on: background 1.02 / 1.09 / 0.94 inside 1.116 |
| e85f6193fbb8 | text + reference requests on the host thread too | 1968 | task 1974 (run 7926) pass | blx04 jobs 042, 047 | byte-identical 6 of 6 each |
| 38047888c4d6 | tests only | 1968 | same | - | - |
| 02551066d492 | docstrings | 1968 | same | - | - |
| 4af6a1471e5b | ErosMax 3 + 2 LCM first + last 10 s on the device by default | 1972 | runs 7931, 7945 pass | blx04 job 053 exact head: 8.585 -> 8.302 s | unset 8 of 8 byte-equal to 1965's on clips, =0 9 of 9 to its off clips |
| d0fc74e5af31 | _call_ref2va has its torch.no_grad() back | 1975 | own opus lane pass, checks 4; review task 1976 cancelled, no verdict | none: output unchanged by construction | no clip change |
| 6b15be50ee83 | tests only | 1975 | same | - | - |
| 3681ba9b426b | LCM_DEVICE_STEP raises on a value other than 0/1 | 1972 fix | run 7945 pass | none needed | no clip change for unset, 0, 1 |
| 48f12d1a5835 | pictures shrunk on a host thread | 1970 | run 7948: cut (flat clip) | - | reverted next |
| 2203c5c939ed | Revert of 48f12d1a5835 | 1978 | checks pass | none needed | models/ equals 3681ba9b426b (git diff --quiet) |
| 92747ceb1666 | device LCM step default: ErosMax 8 + 3 first + last 10 s 1344x768 | 1983 | run 7994 pass on f6dbe2c9caac (models/ equal) | blx04 job 112 seed 42: unset 13.626, =1 13.608, =0 14.635 s | unset == =1 bytes; 1971 job 067 (=1 vs off, seeds 42-44) background 1.004 / 0.932 / 0.909 pass; flicker seed 44 a borderline miss by the letter; pair seen by the owner's agent |
| 7f6a6f2d757a | same, start picture | 1984 | no independent review; own ponytail lane pass on c3aa12b56948 (run 7993) | blx04 job 116 seed 42, head 7a9e7f6782ed (models/ equal to c3aa12b56948): unset 12.787, =1 12.689, =0 13.368 s | unset == =1 bytes; 1971 job 072 background 0.995 / 1.024 / 1.069 pass; luma frames 0/8 misses by the letter; no VERDICT line |
| c3aa12b56948 | same, text | 1984 | same | job 116: unset 12.400, =1 12.586, =0 13.208 s | unset == =1 bytes; 1971 job 072 background 1.125 / 0.699 / 0.981 in band; loudness seed 44, Laplacian, flicker seed 43 misses by the letter; no VERDICT line |

Caveat: 1971's background rows for the three web-default cells were made with =1 on tree
02551066d492; the link to the landed heads is unset == =1 byte-identical there (jobs 112, 116).

Open, to name in the serve line, the note and the hand-off: sulphur's own two commits (review
changes_needed, device proof open); 1984's two commits have no independent review and one seed
on the landed head; 1976 cancelled with no verdict; the by-the-letter misses above.

Serving: /home/sulphur/ltx-server HEAD ea56d04505b pins neither MINIMAX_H3_LCM_DEVICE_STEP nor
MINIMAX_H3_CONDITION_SHORT_ROWS (grep of ltx_server, deploy, scripts, config); it sends
MINIMAX_H3_PROMPT_KEYFRAMES per job (h3.py:949). Served trees per sulphur's records:
54bc1bd94258 (users, blx04), c43101b15110 (f302).

## State 10:52 PST 12-16 (after step 4)

Done:
- Step 3 (hand-over points): `git merge-base --is-ancestor` gives rc 1 for every new key's commit against both served trees
  (54bc1bd94258 users' tree on blx04, c43101b15110 on f302): neither holds any of them. /home/sulphur/ltx-server at
  ea56d04505b5 pins neither MINIMAX_H3_LCM_DEVICE_STEP nor MINIMAX_H3_CONDITION_SHORT_ROWS (git grep and file grep empty):
  set no key. MINIMAX_H3_PROMPT_KEYFRAMES is sent per job at ltx_server/h3.py:949 (reference jobs get 1).
  Lowest commits: LCM_DEVICE_STEP 3 + 2 first + last 4af6a1471e5b, value check 3681ba9b426b, web default start + last
  92747ceb1666, start picture 7f6a6f2d757a, text c3aa12b56948; CONDITION_SHORT_ROWS=0 7e0d7e11c5af (code bf22c029ac1b).
  Message 1701's cell: serving sends MINIMAX_H3_LOWRES_STEPS=0 for its LOWRES_OFF_CELLS (h3.py:367); untouched by the 19.
- Step 4: serve file moved 10:48 PST to c3aa12b56948d8e4dc57859cbd2bf45964c4142c (owner's agent, message id 6701:
  'go, no hold. Moving the serve line to c3aa12b56948 is fine.'). Backup: LTX-RT-SERVE.txt.bak-1216-t1987 in
  /home/smarton/fasth3/private/serve. New line 1, 'off keys in serve over c43101b15110', 'commits in serve over
  c43101b15110' (19 lines), old lines 2-28 unchanged below (diff against the backup: equal).
  `tt-project/harness/bin/fasth3-serve-stale`: no output, rc 0.
- Compile / warm-up answer from code: the device step is in-place scalar multiply and tensor add on the held rows plus one
  small upload a step; no trace, no new model program; only on an untraced pipeline (`not self.trace_denoise`).

Next (exact):
5. `ttp note --to sulphur` (one note, under 4,000 chars, ends `[Authored by AI]`); record its id here.
6. `ttp note "ROWS serve line ..."`.
7. tp-commit this file, `tp-commit --check`, write $TTP_RUN_DIR/result.json (status done, no_push, message for chat c3897f6).
Folders written outside the task folder: /home/smarton/fasth3/private/serve (the serve file and its backup).

## State 11:00 PST 12-16: steps 5 and 6 done
- Step 5: note to sulphur 9fbee6d56f4a5530 sent 10:52 PST (text: note-sulphur.txt, 3891 chars; stored with newlines folded to spaces); `ttp note --status` at 11:00 PST: delivered, sulphur's daemon read it.
- Step 6: ROWS note posted 10:55 PST (text: rows-note.txt, built by build_texts.py). One wrong link in it: ea56d04505b5 is ltx-server's head, not a tt-metal commit; corrected in a note at 10:57 PST and in build_texts.py.
- Re-check 11:00 PST: serve line 1 names c3aa12b56948d8e4dc57859cbd2bf45964c4142c, origin/ltx-rt tip c3aa12b56948, `fasth3-serve-stale` prints nothing, rc 0.
- 10:57 PST updates (blx04 reason line, old Eros restriction, order o1067 for task 1990): no change to this task.
- Chat answer for c3897f6: message.md (built by `build_texts.py message <note id> <stale text>`).
Next (exact): write $TTP_RUN_DIR/result.json (status done, no_push, message = message.md). Nothing else is open.
