"""Builds the ROWS note and the chat message of task 1987 from one list (notes only; no device, no measurement)."""
import re, sys
U = "https://github.com/tenstorrent/tt-metal/commit/"
def L(text):
    # every 12-char sha becomes a link
    # ea56d04505b5 is a commit of the serving project's ltx-server, not of tt-metal: no link
    return re.sub(r"(?<![0-9a-f/\[])([0-9a-f]{12})(?![0-9a-f])",
                  lambda m: m.group(1) if m.group(1) == "ea56d04505b5" else f"[{m.group(1)}]({U}{m.group(1)})", text)
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
commits = [
 "0925f0ad3ad6, 408bea6357c3 (the serving project's own, sulphur task 11397): MINIMAX_H3_PROMPT_KEYFRAMES=0 leaves a reference job's anchored pictures out of its prompt; one reader for the key's value check. Sulphur's review 11399 reads changes_needed until its own f302 device proof passes (no blocking code finding). By code no clip changes unless a reference job carries =0, and serving sends 1 there (ltx_server/h3.py:949). No FastH3 review or device row of their own: every FastH3 job since ran on a head over them.",
 "30858a50f7c5 (task #1954): the LCM step's noise is drawn while the device computes the forward. Independent review pass (run 7891); blx04 8.483 -> 8.448 s; 6 of 6 pairs byte-identical.",
 "bf22c029ac1b, tests 7e0d7e11c5af (task #1957): a short reference uploads at 8192 condition rows. Review pass (run 7883); blx04 job 022 set-up 0.213 -> 0.108 s; 7 of 7 clips byte-equal; the review's open point closed by task #1967 (blx04 job 039: a late long reference binds the full buffer without error).",
 "a4828ebf596f (task #1962): the request's start noise is drawn on a host thread. Review pass (run 7891); blx04 job 030 8.711 -> 8.574 s; 6 of 6 byte-identical.",
 "d2770f22abba (task #1965): MINIMAX_H3_LCM_DEVICE_STEP=1, off by default at this commit. Review pass (run 7909); blx04 jobs a1, a2 (a2 on the exact head) 8.527 -> 8.216 s with =1; off byte-identical; background ratio on against off 1.02 / 1.09 / 0.94, inside the line.",
 "e85f6193fbb8, tests 38047888c4d6, docstrings 02551066d492 (task #1968): text and reference requests draw their noise on the host thread too. Review pass (task #1974, run 7926); blx04 jobs 042, 047; 6 of 6 byte-identical each.",
 "4af6a1471e5b (task #1972): ErosMax's 3 + 2 LCM first + last 10 s job steps on the device by default (a test recipe at serving; no user clip takes it today). Review pass (runs 7931, 7945); blx04 job 053 on the exact head 8.585 -> 8.302 s; unset 8 of 8 byte-equal to task #1965's on clips, =0 9 of 9 to its off clips, so task #1965's background rows hold.",
 "d0fc74e5af31, test 6b15be50ee83 (task #1975): _call_ref2va has its torch.no_grad() back. Its own review lane passed, checks 4 of 4; the independent review (task #1976) was cancelled without a verdict. No clip change by construction, no device job.",
 "3681ba9b426b (task #1972's fix round): MINIMAX_H3_LCM_DEVICE_STEP raises on a value other than 0 or 1. Re-review pass (run 7945); no clip change for unset, 0, 1.",
 "48f12d1a5835 (task #1970; its review cut it for a flat clip) and its revert 2203c5c939ed (task #1978): net nothing, models/ at the revert equals 3681ba9b426b. Never serve a tree that ends at 48f12d1a5835.",
 "92747ceb1666 (task #1983): the device LCM step is on by default for ErosMax's 8 + 3 web-default first + last 10 s job. Review pass (run 7994); blx04 job 112, seed 42: unset 13.626 s, =1 13.608 s, =0 14.635 s; unset and =1 byte-identical; background ratio 1.004 / 0.932 / 0.909 on seeds 42-44 (task #1971, job 067): pass; one flicker miss by the letter on seed 44, borderline; the owner's agent saw the pair.",
 "7f6a6f2d757a (task #1984): the same for the start-picture job. No independent review: its task's own review lane passed on c3aa12b56948 (run 7993). blx04 job 116, seed 42: unset 12.787 s, =1 12.689 s, =0 13.368 s; unset and =1 byte-identical; background ratio 0.995 / 1.024 / 1.069 (task #1971, job 072): pass; misses by the letter: luma against the picture at frames 0 and 8 (seed 42 +0.38 / +0.39, seed 43 +0.09).",
 "c3aa12b56948 (task #1984): the same for the text job. No independent review (same lane). blx04 job 116, seed 42: unset 12.400 s, =1 12.586 s, =0 13.208 s; unset and =1 byte-identical; background ratio 1.125 / 0.699 / 0.981, inside the band; misses by the letter: loudness on seed 44 (1.88 LU), detail at frame 0 seed 43 and frame 24 seed 44, flicker on seed 43.",
]
offkeys = [
 "New over c43101b15110: MINIMAX_H3_LCM_DEVICE_STEP=0 (the host LCM step again on the four listed ErosMax cells; a value other than 0 or 1 raises); MINIMAX_H3_CONDITION_SHORT_ROWS=0 (a short reference at the full condition rows again). No switch on 30858a50f7c5, a4828ebf596f, e85f6193fbb8, d0fc74e5af31: their clips are byte-identical.",
 "Kept, all of them: MINIMAX_H3_ADALN_PRECOMPUTE=0, MINIMAX_H3_AGMM_TABLE_FLOOR=0, H3_VAE_DECODER_MM_FIDELITY=off, MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0, MINIMAX_H3_FLASH_FLOOR_EVERY_CANVAS=1, MINIMAX_H3_REFERENCE_RESIZE_THREADS=1, MINIMAX_H3_CHROMA_RAMP_TRIM=0, MINIMAX_H3_CHROMA_PICTURE_REF=0. The 10Eros-Max v1 low-step 10 s text low-res cell stays off per request (message id 1701) until Steve's look; none of the 19 commits touches it.",
]
handover = [
 "Lowest commit with every fix: MINIMAX_H3_LCM_DEVICE_STEP 3681ba9b426b (the value check); the default for start + last 92747ceb1666, start picture 7f6a6f2d757a, text c3aa12b56948. MINIMAX_H3_CONDITION_SHORT_ROWS=0: 7e0d7e11c5af.",
 "The trees serving runs today, 54bc1bd94258 (users) and c43101b15110 (f302), contain none of these commits (`git merge-base --is-ancestor`: rc 1 for each).",
 "Serving pins neither key anywhere (ltx-server at ea56d04505b5, read only), so there is no pin to lift: no key is to set.",
]
gap = "Against the 8.0 s target (blx04, seed 42 only, measured by task #1983 and task #1984, nothing measured here): start + last 13.63 s, about 5.6 s over; start picture 12.79 s, about 4.8 s over; text 12.40 s, 4.40 s over. Open cut: fewer forwards on the web default (task #1971's rows, due 12:00 PST)."
def rows(note_id, stale):
    t = ["ROWS serve line: moved 10:48 PST 12-16 to c3aa12b56948 (c3aa12b56948d8e4dc57859cbd2bf45964c4142c, the ltx-rt tip; before: c43101b15110), on the owner's agent's word (message id 6701): 'go, no hold. Moving the serve line to c3aa12b56948 is fine.' File " + SERVE + ", backup " + SERVE + ".bak-1216-t1987. " + stale + " Note to sulphur: " + note_id + ".",
         "Commits, 19, oldest first:"] + ["- " + c for c in commits] + ["Off keys:"] + ["- " + o for o in offkeys] + ["Hand-over points:"] + [f"{i}. {h}" for i, h in enumerate(handover, 1)] + [gap,
         "Not validated by the full rule, named: 7f6a6f2d757a and c3aa12b56948 (no independent review; one seed on the landed head), d0fc74e5af31 (no independent verdict), 0925f0ad3ad6 and 408bea6357c3 (sulphur's own, its proof open). Task #1971's background rows for the web-default cells were made with =1 on tree 02551066d492; they hold for the landed heads because unset and =1 are byte-identical there."]
    out = L("\n".join(t))
    q = "Moving the serve line to "
    return out.replace(q + "[c3aa12b56948](" + U + "c3aa12b56948) is fine.'", q + "c3aa12b56948 is fine.'")
def message(note_id, stale):
    t = ["The serve line now names c3aa12b56948 (c3aa12b56948d8e4dc57859cbd2bf45964c4142c, the ltx-rt tip), moved 10:48 PST 12-16 from c43101b15110, on the owner's agent's word (message id 6701): 'go, no hold. Moving the serve line to c3aa12b56948 is fine.' Sulphur has it in note " + note_id + " (filed 10:52 PST). FastH3 changed nothing on a serving box; no device job and no measurement ran in this task (task #1987).",
         "",
         "**What users get once sulphur rolls it out:** the LCM steps of ErosMax's 8 + 3 web-default 10 s 1344x768 jobs (start + last, start picture, text) run on the device by default. No key is to set; `MINIMAX_H3_LCM_DEVICE_STEP=0` turns it off. From the code, the first clip after a deploy pays no new warm-up of its own: the step adds no trace and no model program, only the in-place multiply and add the Euler step already runs plus one small noise upload a step (not measured apart). It runs only on an untraced pipeline.",
         "",
         "**" + gap.split(":")[0] + ":**" + gap.split(":", 1)[1],
         "",
         "**Why the 19 commits count as validated, and where they do not:** 14 FastH3 commits have an independent review pass and are either byte-identical, without a clip change, or carry device rows with a background-stability pass. Five do not meet the full rule:",
         "- 7f6a6f2d757a and c3aa12b56948 (start picture, text; task #1984): no independent review, only the task's own review lane (pass); one seed on the landed head; background stability passes on three seeds, with misses by the letter on other rows (below). The owner's agent looks at job 116's pairs before sulphur's fleet move (task #1988 is putting them in /home/smarton/relayer-momo/fl10b/).",
         "- d0fc74e5af31 (task #1975): its independent review (task #1976) was cancelled without a verdict; no clip change by construction.",
         "- 0925f0ad3ad6 and 408bea6357c3: the serving project's own (sulphur task 11397), its device proof still open; by code they change no clip while serving sends 1 on reference jobs.",
         "No default-on cell lacks a background-stability row. Task #1971's rows for the web-default cells were made with =1 on tree 02551066d492; they hold for the landed heads because unset and =1 are byte-identical there (jobs 112, 116).",
         "",
         "**Commits over c43101b15110, oldest first:**"] + ["- " + c for c in commits] + [
         "",
         "**Off keys:**"] + ["- " + o for o in offkeys] + [
         "",
         "**Hand-over points (in sulphur's note):**"] + [f"{i}. {h}" for i, h in enumerate(handover, 1)] + [
         "",
         "**Check:** " + stale + " The note to sulphur also corrects its note a1bdc40ea793a6bf: the 5.87 s over belongs to the older table against 3.73 s; against 8.0 s the start + last cell is about 5.6 s over.",
         "",
         "**File:** [" + SERVE + "](file://" + SERVE + "), backup [LTX-RT-SERVE.txt.bak-1216-t1987](file://" + SERVE + ".bak-1216-t1987). Proposed next: an independent review of 7f6a6f2d757a and c3aa12b56948."]
    out = L("\n".join(t))
    q = "Moving the serve line to "
    return out.replace(q + "[c3aa12b56948](" + U + "c3aa12b56948) is fine.'", q + "c3aa12b56948 is fine.'")
if __name__ == "__main__":
    print((message if sys.argv[1] == "message" else rows)(sys.argv[-2], sys.argv[-1]))
