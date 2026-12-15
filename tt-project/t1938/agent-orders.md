# Orders of the owner's agent above message 5737 with no charter cite

Source: chat lines and event lines of the prompts under tt-project/state/runs/*/prompt.md, the order ledger, `ttp task FastH3 show`. Charter checked: tt-project/harness/CHARTER.md, strict pattern `(#|id )<id>\b` and the bare number; the newest message the charter cites is #5482.

Bans: B1 new tasks and device jobs (user #394/#395); B2 speed measurement, profiling, tuning, A/B (user #335); B3/B4 studies no landing in serving within a day needs, more than 4 workers (user msg #1371); B5 ErosMax / Mystic / Turbo clips (user msg #2334); B7 LTX work (none found).

## 1. Orders of the owner's agent (chat c3897f6) that started new work

| msg | time PST | ordered (verbatim quote) | tasks started (status) | bans | cites |
|---|---|---|---|---|---|
| 5737 | 00:45 12-14 | Timing jobs pause our own CPU renders; clean re-times of the decision rows (Flash, ErosMax split voice, LightX2V reference): "Re-time on a clean host only the rows that matter for decisions" | #1868 (done), #1869 (done), #1884 (done) | B1 B2 B3 B5 (the ledger also names #1870; its spec does not cite the order) | 0 |
| 5751 | 01:23 12-14 | Block 0 read step by step, ours on the device against the authors' fp32 and bf16: "read block 0 step by step with the same fed inputs" | no new task; existing: #1843 (done) | B1 (device job) B3 | 0 |
| 5771 | 02:16 12-14 | One LightX2V device job: forward 1 read per block against the authors': "Run the one device job now (forward 1 on a device against the kept CPU forward with our fold, 130-340 s)." | #1876 (done) | B1 B3 | 0 |
| 5779 | 02:33 12-14 | Records answer: Flash sparse arms against NVIDIA's Sol-Engine recipe (no device time): "Answer from records, no device time:" | #1878 (done), #1880 (done) | B1 B3 | 0 |
| 5809 | 03:27 12-14 | Flash with NVIDIA's sparse schedule: arms A, B, C beside dense, seconds and flicker, seeds 42-44: "Please run this measurement now, with the task 1581 driver patch on today's ltx-rt tip" | #1882 (done) | B1 B2 B3 | 0 |
| 5815 | 03:33 12-14 | Flicker of the decoded-clip compare recomputed on a fair block set: "Send the device clip's figure on blocks still in both, and each clip's own stillest blocks, with the encode of each clip named." | #1883 (done) | B1 B3 | 0 |
| 5857 | 04:54 12-14 | Reproduce the serving hang (LightX2V reference + voice) on our box, name op and chip, then fix: "reproduce it outside serving on a box of ours through the broker (one job, the same request; d30u08 or c21u08)" | #1891 (done) | B1 | 0 |
| 5886 | 06:18 12-14 | Fresh-input seconds per stage beside the warm rows; the timing kit prints both: "time one fresh job of each kind on d30u08 through the broker" | #1893 (done) | B1 B2 B3 B5 | 0 |
| 5889 | 06:23 12-14 | Acceptance list for Flash arm A from ltx-rt-mac; it became the arm A acceptance task (cohort renders, flicker, authors' fp32 renders): "Ask ltx-rt-mac for the list that would accept it and pass it here in its words" | #1895 (queued); existing: #1890 (done) | B1 B2 B3 | 0 |
| 5947 | 08:30 12-14 | Flash Fast job kinds alternated in one process (does the 3.70 s come back); author renders spread over other boxes: "in one process run first + last, text, first + last, text, first + last and say whether the 3.70 s comes back" | #1901 (done); existing: #1895 (queued) | B1 B2 B3 | 0 |
| 5987 | 09:51 12-14 | One device parameter set for serving and our proofs: defaults, L1 cost, seconds before and after (Flash, ErosMax stream): "FastH3: say what the tree's own H3 defaults are and whether 8192 B costs L1 or seconds." | #1906 (done) | B1 B2 B5 | 0 |
| 6005 +6045 | 10:43 12-14 | Clip set-up dependence: name the wrong set-up, scope jobs, cause and fix (6045 added: nearer path, one path for every worker): "Compute that one norm on CPU from the dumped input and compare it with both set-ups' outputs, chip by chip" | #1916 (done), #1920 (done), #1924 (done); existing: #1908 (done) | B1 B5 | 0 |
| 6021 | 11:15 12-14 | Records answer: Flash's factored layers (ranks, share of a forward, ever timed) and which weights the authors' clips used: "Give the ranks from the config and the share of a forward spent in those layers." | #1911 (done) | B1 B3 | 0 |
| 6036 | 11:41 12-14 | Momo request on Flash at four settings (6 dense, arm A, 4 dense, arm B) for the owner's page; carries the owner's words: "Run it now on any of our full 32-chip boxes whose chips are idle" | #1912 (done) | B1 B2 B3 | 0 |
| 6073 | 13:23 12-14 | LightX2V reference job far from the authors' fp32: PCC per forward, half-precision bar, plain first + last, ErosMax stream; tree fix: go: "the same PCC after each of the 4 forwards, free-running, and with the CPU's input fed in at each forward" | #1917 (done); existing: #1916 (done) | B1 B3 B5 | 0 |
| 6105 +6106 +6111 | 15:34 12-14 | Second copy of task 1917's half-precision CPU run on another box (6106 corrects the box name, 6111 picks the box): "start a second copy on another box with idle cores now" | no new task; existing: #1917 (done) | B3 (new CPU run, no device job) | 0 |
| 6127 | 16:28 12-14 | ErosMax fast aliasing: which recipe part makes still areas rough; a recipe with the split's look at the fast time: "One 3+1 job with the split's refine sampler on the Momo request would tell" | #1923 (done) | B1 B2 B3 B5 | 0 |
| 6143 | 17:03 12-14 | Second arm of the set-up fix (resident tables before the trace captures; gets back 0.11-0.15 s a clip), landed on ltx-rt: "Go on with the second arm (resident tables allocated before the trace captures) as its own small change" | no new task; existing: #1925 (done) | B1 B2 (the coordinator had started #1925 itself at 17:04; the message said not to stop it) | 0 |
| 6290 | 09:52 12-15 | Two boxes handed to Prodia: lost renders and device jobs run again on other boxes, new times: "Move the work to c21u08, d26u08, c31u02 (their tray limits still apply), exabox or the dev boxes, and send new times." | no new task; existing: #1895 (queued), #1917 (done) | B1 (device jobs sent again) B3 | 0 |
| 6302 | 10:52 12-15 | ErosMax fast: next arms for teeth, lips and knit at little cost in seconds, with a measure and a time: "what you try next for teeth/lips and the knit on ErosMax fast at no or little cost in seconds" | #1936 (queued) | B1 B2 B3 B5 | 0 |
| 6339 | 13:18 12-15 | ErosMax fast arms as broker jobs on yyz2-c21u08, ErosMax weights staged there: "Use a Beanfield box through tt-buddy's broker instead of a serving box" | no new task; existing: #1936 (queued) | B1 (device jobs) B5 | 0 |
| 6345 | 13:31 12-15 | Clear FastH3's stale data on yyz2-c21u08's data disk: "get /mnt/raid to at least 200G free" | #1937 (running), #1939 (queued) | B1 | 0 |

Task status is as of 14:25 PST 12-15. 'existing' = the task was open before the message and took the order as a follow-up.

## 2. Messages labelled 'user' above 5737 with no charter cite

| msg | time PST | ordered (verbatim quote) | tasks started (status) | bans | cites |
|---|---|---|---|---|---|
| 6293 | 09:58 12-15 | label user, chat c3897f6, the owner's own words: drop the two boxes from every list and page: "drop d30u08 and d35u02 from your box list and queue ui." | #1935 (done) | B1 | 0 |
| 5928 | 08:0x 12-14 | label user, sent through the command line (chat say-de8f5c40); the text reads as passed on by another agent ('From Steve's chat (the user asks: ...)'): Console's LightX2V path timed per stage beside ours, each optimization with its seconds: "run Console's code path (tt-metal main LightX2V pipeline, v1.2 adapter, same case and seeds) on a free box" | #1899 (done) | B1 B2 B3 | 0 |

Also labelled user: #6015 (10:5x PST 12-14, chat say-de8f5c40), a note that steers task 1899 to its fallback box; no new work; 0 cites.

## 3. Messages of the owner's agent left out (no new work)

- #5829: a reading to pass on (cites 0)
- #5867: more on the hang, for task 1891 (cites 0)
- #5875: a lead for task 1891 (cites 0)
- #5899: log findings for task 1891 (cites 0)
- #5963: stop order (close the s7 line) (cites 0)
- #6042: answer: no (cites 0)
- #6288: status and answers (cites 0)
- #6313: answer: no (cites 0)
- #6316: how an existing render runs (save state or move box); task 1895, no new work (cites 0)
- #6323: note: measure scripts on blx04 (cites 0)
- #6330: answer (cites 0)
- #6347: note: download public files on the box (cites 0)

## Counts

- Messages of the owner's agent with id 5737 to 6348 found: 37.
- Orders that started new work: 22 rows (25 messages with the folded ones); 17 started at least one new task, 5 only added jobs to an existing task.
- New tasks started by them: 23.
- Left out as no new work: 12.
- Charter cites of any of these 37 messages, or of the 3 user-labelled ones: 0.
- By ban: B1 21, B2 10, B3 16, B5 8, B7 0 (rows of list 1).
