"""Task 1895: binds where the text conditioning of the ex2 author renders comes from into MANIFEST-ADDITIONS.json, as
ltx-rt-mac's note 189e4a84fa7a4d4e asks: a new key ex2_text_conditioning_1 beside ex2_s45_restart_1, which stays as bound.
Run once; a second run changes nothing but the key's own text. No threshold, rule or frozen file is touched. Every value
was read by run 8036 on 2026-12-16 (11:59-12:04 PST) from the files the key names (record: order6367/ex2-text-state-source.txt);
nothing is computed here but the sha256 of the record, of the kept list and of this manifest's predecessor."""
import hashlib, json, os, subprocess

H = os.path.dirname(os.path.abspath(__file__))
P = H + "/MANIFEST-ADDITIONS.json"
REC = H + "/order6367/ex2-text-state-source.txt"
LST = H + "/order6367/SHA256SUMS.h3-text"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
m = json.load(open(P))
pred = subprocess.run(["git", "-C", H, "show", "HEAD:./MANIFEST-ADDITIONS.json"], capture_output=True, check=True).stdout
head = subprocess.run(["git", "-C", H, "log", "-1", "--format=%h", "--", "MANIFEST-ADDITIONS.json"], capture_output=True,
                      check=True, text=True).stdout.strip()
assert "ex2_s45_restart_1" in m, "the restart key must be there first"
if "ex2_text_conditioning_1" in m:
    pred_of = m["ex2_text_conditioning_1"]["predecessor_of_this_file"]
else:
    pred_of = {"commit": head, "sha256": hashlib.sha256(pred).hexdigest()}
m["ex2_text_conditioning_1"] = {
    "what": "the source and input identity of the text conditioning that the author renders of ex2 (seeds 45 and 46) read, "
            "bound from kept evidence as ltx-rt-mac's note 189e4a84fa7a4d4e asks; what could not be recovered is under "
            "unverified",
    "written": "2026-12-16 12:04 PST, run 8036",
    "status": "ex2-s45's R stays a provisional author reference. No full restart and no new render for these gaps. "
              "Acceptance still needs matched-input evidence and the frozen calibration criteria; the controls in flight go "
              "on under the existing recipe; the freeze over all six comes before any A-R figure; lossless and "
              "delivered-encode rows stay apart; thresholds, RULE and RULE-v2 unchanged",
    "predecessor_of_this_file": pred_of,
    "record": {"file": "tt-project/t1895/author/order6367/ex2-text-state-source.txt", "sha256": sha(REC)},
    "bound_from_kept_evidence": {
        "output": {
            "file": "text-state.pt (the conditioner's state: prompt embeddings, token tags, keyframes and anchors, pictures, "
                    "size), one per scene: ex2-s45 and ex2-s46 read the same file",
            "sha256": "9e7b1c56ad3186614bab173b9c4807d56101ed3cea71a2151b6905b821a42268",
            "bytes": 56163965,
            "text-state.json_sha256": "a8534f3b2279cb4cd243f299d40a5e413e5b79c92c6b254448e39079077be83f",
            "where_equal": "the step's own log line on the box (10:10:27 PST 12-14), the pull to the project host "
                           "('5 files, equal to the box'), the project host's copy read 12:00 PST 12-16, "
                           "author/order6367/SEED-ex2.sha256, and yyz2-c31u02's copy (sha256sum -c at 12:02 PST 12-16)"},
        "inputs": {
            "declared_in_text-state.json": {
                "prompt_sha256": "9add9ef79edb2e915ef8bf5140776c030e84875ea4f8a1a877517afcf13c4364",
                "image_sha256": "b4c94e901edf2b22ccccb113e48fdb1161449e90775b38335cd4a34c92946df8",
                "last_image_sha256": "1fcb70131aafb5e79cfd8ffc08d4050cb278d3ea5ac733c558bc001def9083a7",
                "num_frames": 243, "height": 768, "width": 1344},
            "equal_to": "in/ex2-prompt.txt, in/ex2-first.png and in/ex2-last.png of the staged MANIFEST.sha256 and of "
                        "ex2_s45_restart_1.inputs; the step's log gives the same sha256 prefixes and a prompt of 1352 "
                        "characters",
            "seed_argument": "45 (the step's command line; the conditioner is called without the generator)"},
        "made_by": {
            "when": "2026-12-14 10:07:01 to 10:10:26 PST (183 s in the conditioner)",
            "box": "yyz2-d30u08, host CPUs, 14 threads",
            "step": "text1895a.sh text ex2 -> ref1517.py flash --text-only; conditioner blocks ['before_encode', "
                    "'text_encoder']",
            "text1895a.sh": "c5325b51942d91b27d0fd50b649530336ca2b46a1dda5a69de61fdf57a379a87 (equal to this folder's file)",
            "ref1517.py": "ae6ea518f9d35ceeacbdabf10c88d16329fca980a2f8af56c4275bc5164fcfb4",
            "job1895a.sh": "5e574e9c2b4040f3dc42758dccf33aae06f520efc77dff993c52e0bbf8380440",
            "staged_MANIFEST.sha256": "379a6f8f2207df6e3cfd9d072be775881f8f2a131a969073cf7982b3edebf396 (37 lines; the "
                                      "project host's staging copy of 10:01 PST 12-14 still passes its own check)",
            "text_encoder_files": {
                "list": "tt-project/t1895/author/order6367/SHA256SUMS.h3-text", "sha256": sha(LST),
                "lines": "36: text_encoder 23, processor 7, tokenizer 4, top level 2",
                "check": "the step's log line of 10:06:58 PST 12-14: 'text encoder: hashes to our list (36 files, read in "
                         "place)', in /mnt/raid/smarton/fasth3-d30u08/models/minimax-h3"},
            "authors_source": "commit file reads dc67ea77de7795a570a41f98dc97e48f66a5828b (the set-up stops otherwise); "
                              "task 1841's copy under /mnt/raid/smarton/fasth3-t1841/src-flash/repo/src",
            "python_packages": "torch 2.14.0+cpu, diffusers 0.40.0 (the step's header line); task 1841's venv",
            "logs": {"tt-project/state/runs/7447/text-ex2.remote.log":
                     "d68b4e399be2b0dce1239c289446262ff504b8dc24077563331e6b6a5db2f9c4",
                     "text-ex2/run.log on the project host":
                     "c7ceb5640163c639bba6b59b8fba63daf7655a491909571c079c900d67ffc9dc"}},
        "read_back_by_the_render": {
            "job_check": "job1895a.sh checks seed/ex2/text-state.pt and text-state.json against SEED-ex2.sha256 before "
                         "each start and stops otherwise",
            "loader_check": "ref1517.py compares the six fields of text-state.json with the request (prompt, both "
                            "pictures, frames, size) and stops on a difference",
            "ex2_s45_both_processes": "run.log line 5 (16:45:16 PST 12-15) and line 160 (23:54:59 PST 12-15, after the "
                                      "restart): 'conditioning read from text-state.pt', the same nine state keys",
            "loader_then_and_now": "the loader that made the file (ae6ea518...) and the restart's loader (48168ddb...) "
                                   "differ by 116 added lines and no removed or changed line; the conditioner and the "
                                   "read-back of the file are in no hunk"}},
    "unverified": [
        "Nothing on yyz2-d30u08 can be read again (the box is no longer FastH3's to use): its hash-text.log, setup.ok and "
        "made/text-ex2 are known only through the log lines and the pulled copies named above.",
        "The box's own MANIFEST.sha256 was not hashed in the log. That the box held the staged files rests on the staging "
        "copy on the project host and on the set-up passing its check at 10:03:54 PST 12-14.",
        "The text encoder's files are bound by the pass line against the 36-line list, not by per-file hashes logged from "
        "the box.",
        "Packages of task 1841's venv other than torch and diffusers (transformers, tokenizers and the rest), python, "
        "kernel, CPU and libraries of yyz2-d30u08 were not recorded by this task for that step.",
        "The authors' source on that box is bound by its commit file only; its files were not hashed there (the tree "
        "sha256 62c88e08... of ex2_s45_restart_1 was read on other boxes).",
        "The text state was computed once. No second computation exists, on that box or another, so nothing shows that "
        "the conditioner gives the same bytes on another host or thread count.",
        "Equality of the conditioning in memory between the two processes of the ex2-s45 restart is not logged: both read "
        "the same file bytes behind the two checks above; no hash of the loaded tensors was written."],
    "kept_unchanged_from_ex2_s45_restart_1": {
        "missing_checkpoint": "blockstate-f4-b07.pt is kept nowhere (gaps, first line)",
        "unchecked_read_back_digest": "the file sha256 was taken at the save only (gaps, second line)",
        "earlier_loader_proof": "the order-6316 resume proof was made with loader e3c4f9ff... and stays excluded: it does not "
                                "validate the changed loader 48168ddb...",
        "logged_hashes": "the logged hashes do not establish that the kept state was verified",
        "key_gap": "the checkpoint key still does not cover the text conditioning, masks or layout arguments of forward 4 "
                   "(gaps, third line); this key binds the file they come from, not their values in memory"},
    "plan": [
        "the controls in flight finish under the existing recipe; RULE-v2-author is frozen over all six before any A-R row",
        "lossless and delivered-encode rows are reported apart",
        "five or six calibrated clips are not taken as author matching or as a Flash qualification; no verdict of ours",
        "a new diagnostic, if one is needed, uses the shortest faithful saved-input block or forward (the saved forward "
        "and block states); full 10 s clips only for what depends on the duration"],
}
tmp = P + ".tmp"
json.dump(m, open(tmp, "w"), indent=1); open(tmp, "a").write("\n"); os.replace(tmp, P)
print("bound", m["ex2_text_conditioning_1"]["record"]["sha256"][:16], "list", sha(LST)[:16], "file", sha(P)[:16])
