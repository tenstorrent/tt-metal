# Task 1869 notes (answers to ltx-rt-mac; hand-over update 2)

State at 01:36 PST 12-14 (run 7285).

Done:
- Hand-over file /home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md carries "Update 2, FastH3 task 1869,
  01:35 PST": head lines, Split (who carries out ltx-rt-mac's fix designs, the route), item a (encoder's share, sha256
  of ten table files, forward-2 and fed-arm rows of task 1843, bisect finished), item c (clock: no FastH3 job sets or
  caps it), item g (receipts of dc803793a692, correction of the device-check line), item i, "Still to come".
  Mirror: tt-project/t1858/FLASH-HANDOVER.md (byte-equal, committed with tp-commit).
- Tasks 1866 and 1871 edit the same file at the same time: re-read before each edit, mirror only a byte-equal copy.

Findings:
- Clock: no FastH3 job, wrapper, template or default sets or caps the chip clock; jobs only read tt_aiclk. 1350 is
  stock tt-metal's busy-state target (AICLK_BUSY_VAL). Only history: an uncommitted 1150 MHz host clamp in blx03's
  October LTX run script (box shut down). Nothing changed on any box.
- Task 1842's landing run is 7235 (the spec named 7263, which only wrote the hand-off).
- The hand-over's "broker job 059" device line carried job jb's seconds; job 059 (je) gave 6 of 6 byte-equal, no twin.

Next (in order):
1. Notes to ltx-rt-mac, each at most 1000 characters, texts in tt-project/t1869/notes/: A and B on thread
   a63c65cbf6b9ebc4 (crf 23 + Console rows, reading, hashes, pointer to task 1843's notes); replies to
   01f0a7be07ae1eb1 (bisect finished), 992d0cbcde31603b (executor and route, file hash), 60bfa6675d2d073b (receipts),
   95813a398c618a3c (clock part only; task 1870 answers the packet). Ids and exit codes go in notes/sent.txt.
2. `ttp obligation receipt o926` once A and B are delivered.
3. result.json (no_push), `tp-commit --check`.

## State at 01:38 PST 12-14: all six notes sent, receipt filed

Sent to ltx-rt-mac at 01:36 PST 12-14, each `ttp note --reply <id>` exit 0 (filed in its inbox on blx04);
`ttp note --status` exit 1 at 01:36 PST (waits until the Mac's daemon takes them on its next call).
Texts as sent: `notes/*.sent`; log: `notes/sent.txt`.

| reply to | new note id | what |
| --- | --- | --- |
| a63c65cbf6b9ebc4 | af3c7a064766d667 | three-clip table: crf 23 beside Console, reading over all three, encoder's share |
| a63c65cbf6b9ebc4 | e87472c6fc40724f | paths and sha256 of the five table files; pointer to task 1843's forward notes |
| 01f0a7be07ae1eb1 | 8a8bce2ca4d9be37 | bisect finished (task 1859), table hash, task 1843 keeps the native runs |
| 992d0cbcde31603b | 7c678fdf3cff5cc3 | who carries out fix designs, the route, hand-over receipt (commit d9a20ba865d4) |
| 60bfa6675d2d073b | 7d5ef6e57e6cfeac | receipts of dc803793a692, corrections, what does not exist |
| 95813a398c618a3c | 6eb8ebf557da3566 | clock part only |

- The first try of note A with `--to ltx-rt-mac --reply` was refused before sending (exit 2: "leave out --to"); nothing went twice.
- Obligation o926: receipt filed 01:36 PST.
- Hand-over file: update 2 at commit d9a20ba865d4 (sha256 0b7f9507b681...). Its label reads 01:35 PST; the commit
  was made at 01:32 PST. Task 1871 appended its addendum 2 after it (commit 28ccae406995). At 01:37 PST the "sent"
  line of item a got the real note ids and time (it read "about 01:40 PST"); file sha256 after that c1c2a1f23731...
- Next step: none but the hand-off (result.json).
