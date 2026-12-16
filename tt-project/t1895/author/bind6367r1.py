"""Task 1895: binds the restart record of the authors' fp32 render of ex2 seed 45 (author/order6367/ex2-s45-restart-1.txt)
into MANIFEST-ADDITIONS.json: key ex2_s45_restart_1, and the resumes list gets the resumes it lacked. Run once after
records6367.py; a second run changes nothing but the key's own text. No threshold, rule or frozen file is touched.
Every value below was read by run 7997 on 2026-12-16 (10:25-10:35 PST) from the files it names; nothing is computed here
but the sha256 of the record and of this manifest's predecessor."""
import hashlib, json, os, subprocess, sys

H = os.path.dirname(os.path.abspath(__file__))
P = H + "/MANIFEST-ADDITIONS.json"
REC = H + "/order6367/ex2-s45-restart-1.txt"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
m = json.load(open(P))
pred = subprocess.run(["git", "-C", H, "show", "HEAD:./MANIFEST-ADDITIONS.json"], capture_output=True, check=True).stdout
TENSOR = "7172bcfb6dd27587d3e9f4725f04f4b5770692f5914a8423a5e7025192181998"

have = {(r["case"], r["when"]) for r in m["resumes"]}
for r in [
    {"case": "ex2-s46", "forward": 1, "after_block": 45, "when": "2026-12-15 16:33:19 PST", "state": "blockstate-f1-b45.pt",
     "state_tensor_sha256": "c0a79d9d645243fd116ba4df66de3929981b9dd3e00d5d42c513731d1eabcacb", "box": "yyz2-d26u08",
     "threads": "15 throughout from here (the 30-thread run was set aside)",
     "why": "back to the 15-thread recipe (order_6367_records, cases, ex2-s46, back_to_15_threads); not a loss of the render",
     "record": "state/ex2-s46/run.log line 190", "added_by": "run 7997, 2026-12-16"},
    {"case": "ex2-s45", "forward": 4, "after_block": 7, "when": "2026-12-15 23:56:01 PST", "state": "blockstate-f4-b07.pt",
     "state_tensor_sha256": TENSOR, "box": "yyz2-c31u02", "threads": "15 before and after (CPUS 6-20)",
     "why": "the box was restarted (not by FastH3); the render's restart waiter started it again",
     "record": "ref-ex2-s45/RESUMED.txt on yyz2-c31u02 (one line); bound in ex2_s45_restart_1", "added_by": "run 7997, 2026-12-16"},
]:
    if (r["case"], r["when"]) not in have:
        m["resumes"].append(r)

m["ex2_s45_restart_1"] = {
    "what": "the restart record of ex2 seed 45 bound into this manifest, as ltx-rt-mac's note 93b8a8442c1398b9 asks (read "
            "through the coordinator's update of 2026-12-16 00:22 PST; the note's own text was not readable by run 7997)",
    "written": "2026-12-16 10:40 PST, run 7997",
    "status": "provenance for a provisional author reference R of ex2-s45; no full restart of the render. Final acceptance "
              "still needs the frozen calibration and the author-comparison checks, lossless and delivered-encode rows "
              "apart, and the freeze over all six cases before any A-R figure; thresholds and RULE-v2 unchanged",
    "predecessor_of_this_file": {"commit": "e28a8e8ed2c9", "sha256": hashlib.sha256(pred).hexdigest()},
    "record": {"file": "tt-project/t1895/author/order6367/ex2-s45-restart-1.txt", "sha256": sha(REC),
               "written": "2026-12-16 00:06 PST, run 7796"},
    "event": {
        "box": "yyz2-c31u02 (hostname bh-glx-803-c31u02)", "box_up_since": "2026-12-15 23:50:44 PST",
        "job_before": "ref-ex2-s45y (run 7711), process start 2026-12-15 16:45:15 PST after the move from yyz2-d26u08",
        "job_after": "ref-ex2-s45-r1 (run 7711, started by author/rewatch6367.sh), process start 2026-12-15 23:54:59 PST, "
                     "python pid 23980",
        "restarts_of_this_render": "one: state/ex2-s45/RESTARTS has one line, the box's RESUMED.txt has one line, the "
                                   "box's run.log has two process starts (16:45:15 and 23:54:59 PST 12-15). The watcher's "
                                   "'no answer' line of 03:11 PST 12-16 was the route to the box, not the render",
        "lost": "about 13 min: the unfinished work on block 8 of forward 4 (23:42:57 to 23:56:01 PST 12-15)"},
    "checkpoint": {
        "file": "blockstate-f4-b07.pt",
        "meaning": "the state after block 7 of forward 4 (blocks 1-7 of 50 done). Execution continued at block 8: block 8 "
                   "is the first block computed after the restart; blocks 1-7 were not computed again",
        "tensor_sha256": TENSOR,
        "file_sha256": "92d72060406740a4b4c640c3e5b179fcf7c7fd6c9a60aa29e15c2e92cf79ad3a",
        "bytes": 1671013444,
        "saved": "2026-12-15 23:42:57 PST, before the restart (run.log line 155: tensor and file sha256)",
        "read_back": "2026-12-15 23:56:01 PST, after the restart (run.log line 179 and RESUMED.txt: tensor sha256, equal)",
        "same_as_block_6": "block 7 is one of the three blocks the Flash config drops (dropped_blocks [6, 21, 22], counted "
                           "from 0), so blockstate-f4-b06.pt has the same tensor sha256 (file sha256 "
                           "36c5b7241482cec0c7b5442b32a86c89ea1818cfa9989c45ce5b8fdad358acc9, run.log line 154)",
        "first_states_after": {"blockstate-f4-b08.pt": {"saved": "2026-12-15 23:59:42 PST", "tensor_sha256":
                               "1d8b0d6d77305c8c02b37bc4e52f8013dcf4457674b090ce4870e2850161b704", "file_sha256":
                               "3d9b924d4e9994d73a3869b9cc6fccb29da591d5e29c33f89c73244926043488"},
                               "blockstate-f4-b09.pt": {"saved": "2026-12-16 00:03:06 PST", "tensor_sha256":
                               "98a982e7cec01e437cbf72d8731eee7f280649ef62646763c10295a349b563f1", "file_sha256":
                               "57cbe12a35eac8529c251d955a8bde8970120058497bf44538ee68fa78e9637d"}}},
    "saved_states_of_forwards_1_to_3": {
        "how_read_back": "the authors' loop runs again from its start; a saved forward's output is handed back only when "
                         "its saved input (video latents, audio latents, endpoint timestep) equals the loop's by "
                         "torch.equal (run.log lines 176-178)",
        "forward00.pt": {"sha256": "3d6e9dc604f253a631334326266fc3698ffaf5eaa177f7ae994d0126b305734b", "made_on": "yyz2-d26u08"},
        "forward01.pt": {"sha256": "50e76858f655510d977651a01ac1c712e4a44669689c264ce40cd94c2409e2e4", "made_on": "yyz2-c31u02"},
        "forward02.pt": {"sha256": "c5210234a371d927425d329788adb69b4acfa1586635bb3743d71d01ad61c0cf", "made_on": "yyz2-c31u02"},
        "where": "sha256 of the project host's copies (state/ex2-s45/SHA256), equal to the box's at the copy"},
    "source": {
        "authors_source_py_tree_sha256": "62c88e08570128a5eece7271c7d244c94f51cc42bbc04942c2f9880de166adc3 (11 files)",
        "ref1517.py": "48168ddb413863fc8aff85d14280a4af5d492157fbdd688709e62bf86c3e8692",
        "job1895a.sh": "c6754461a10382f63f3a69795c916a2c2ce7f04eb4da42b10b49828d5c62923d",
        "chain1895a.sh": "07df12cd1ef7ceb473ed290e47fc6cbb87c3f9e0758d81528e038eaff5d0fc27",
        "read": "on yyz2-c31u02 after the restart, 2026-12-16 10:28-10:32 PST; equal to the values of order_6367_records, "
                "identities (read 2026-12-15 16:07 PST) and to the files of this folder"},
    "dependencies": {
        "python": "3.10.12 (identities of 2026-12-15 16:07 PST; not read again)",
        "torch": "2.14.0+cpu", "diffusers": "0.40.0",
        "site_packages_dist_list_sha256": "d435727c0595d4b2ee82177751fb7fa2da761a3bb931c3308e72c38678e0256d (51 packages)",
        "libtorch_cpu.so": "608d3f889f368ae66591b0abf06da03cf33330411a30c810d4f2008620e7c60c",
        "libgomp.so.1": "dcb9bd5cc517b0a23cf5923864abeee11ee00ba11abe9b3089388f50f7ba4628",
        "kernel": "6.8.0-106-generic", "cpu": "AMD EPYC 9354P 32-Core",
        "read": "torch and diffusers: the header line of both processes (run.log lines 1 and 156); the rest on the box after "
                "the restart, 2026-12-16 10:28 PST: all equal to the identities read before it"},
    "inputs": {
        "ex2-first.png": "b4c94e901edf2b22ccccb113e48fdb1161449e90775b38335cd4a34c92946df8",
        "ex2-last.png": "1fcb70131aafb5e79cfd8ffc08d4050cb278d3ea5ac733c558bc001def9083a7",
        "ex2-prompt.txt": "9add9ef79edb2e915ef8bf5140776c030e84875ea4f8a1a877517afcf13c4364",
        "text-state.pt (the text encoder's output, made 2026-12-14 10:10 PST, read back at every start)":
            "9e7b1c56ad3186614bab173b9c4807d56101ed3cea71a2151b6905b821a42268 (box and project host equal)",
        "seed": 45, "SEED-ex2.sha256": "bd827327d9a1f0c2b115094a9291ef8c87fbcc2ebfb0824b40a76ce4da7cf5d0",
        "noise-s45.sha256": "f95bf32b078ef58740a324b83a6a620455e42ea1b186aaeaebac9a0a440b80ef",
        "noise": "the four draws (condition aacab086aa1fa8ab, condition2 635c2571c542e5bb, video b1998f6fcd2c1b3d, audio "
                 "63a343c5686eec86; sha256 prefixes of the tensors) are logged equal to the authors' own draws in both "
                 "processes (run.log lines 13-20 and 168-175)",
        "weights": "fl2va_bf16 under w/ on the box, checked by the job against bin/SHA256SUMS.fl2va_bf16 "
                   "(ed08d6110c30...) at the start; chain line of 23:54:55 PST 12-15: 'the staged files are whole'",
        "box_MANIFEST.sha256": "0245f56a80669c2f4ae46a5197c481fe2c4851ebe500ecbb871584bea932969b (122 lines)"},
    "recipe": {"dtype": "float32 on CPU", "forwards": 6, "frames": 243, "size": "1344x768", "threads": 15,
               "loop_threads": "0 (= the same 15)", "cpus": "6-20", "nice": 19,
               "same_before_and_after": "job lines of 16:45 PST and 23:54:56 PST 12-15: CPUs 6-20, 15 threads (loop 0)",
               "grid": [1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0]},
    "resume_contract": {
        "restored_from_files": [
            "the text conditioning (text-state.pt)", "the four noise tensors (the tree's files, logged equal to the draws)",
            "the outputs of forwards 1-3 (forward00-02.pt), each behind the equality check of its input",
            "forward 4: the hidden state after block 7 (the tensor h of blockstate-f4-b07.pt, float32)"],
        "checked_at_the_read_back_of_the_checkpoint": [
            "the file's forward number and block index fit its name",
            "sha256 of the tensor as read equals the sha256 stored in the file",
            "the file's key equals the key of the input the loop handed forward 4 after the restart; key = sha256 of the "
            "forward's video latents, audio latents, timestep and endpoint timestep. So forward 4's input after the "
            "restart is hash-equal to its input before it"],
        "made_again_by_the_new_process": [
            "the model load from the weight files", "the loop's own state (scheduler steps 1-3 run again on the read-back outputs)",
            "all that forward 4 computes before and around the block stack from its inputs (embeddings, positions, the "
            "blocks' other arguments)", "blocks 8-50 of forward 4, forwards 5 and 6, the decode"]},
    "gaps": [
        "The checkpoint file is not kept. The render keeps the newest two block states, so blockstate-f4-b07.pt left the "
        "box at block 9's save (00:03 PST 12-16); the project host's copy was cut by the restart at 125272064 of "
        "1671013444 bytes and was not completed. Its tensor and file sha256 stand in the run.log and RESUMED.txt only "
        "and cannot be computed again.",
        "The file sha256 was taken at the save only. At the read-back the script checks the tensor against the sha256 "
        "stored inside the same file and the key, not the file's bytes against the logged file sha256.",
        "The key does not cover the text conditioning, masks or layout arguments of forward 4. They come from "
        "text-state.pt (same sha256) and the new process's own set-up and were not compared with the values of the "
        "process before the restart.",
        "The saved state is the one tensor a block returns. Whether blocks 1-7 leave anything else behind that blocks "
        "8-50 read in the same forward was not read from the model code by this run; a tensor hash does not show it.",
        "A random draw inside the transformer's blocks 1-7, if the model made one, would not be repeated; none is logged, "
        "and this was not read from the model code.",
        "No hash of block 8 of forward 4 exists from before the restart (it was unfinished), so no block of forward 4 "
        "after the checkpoint has a before/after pair.",
        "Microcode and firmware of the box before and after its restart are not recorded; kernel, CPU model, python "
        "packages and libraries are equal."],
    "resume_equivalence_evidence": [
        {"evidence": "resume_proof of this file (order 6316): ex2-s45, forward 1, block 2 computed straight and after a "
                     "resume after block 1: equal bytes",
         "loader": "ref1517.py e3c4f9ffd4f8... (commit 0458c4c46d24): NOT the sha256 of the restart's loader 48168ddb4138... "
                   "(commit 76db824ee05d). git diff of the two: 10 added lines, the --loop-threads option and its five "
                   "lines in forward_or_replay, inactive at loop threads 0; the block-state save and resume code is unchanged",
         "source": "match", "recipe": "match (float32, 15 threads)", "box": "yyz2-d26u08, not yyz2-c31u02",
         "position": "forward 1 after block 1, not forward 4 after block 7",
         "reuse": "not reused as proof for this restart: the loader's sha256 differs. Listed for ltx-rt-mac to weigh"},
        {"evidence": "order6367/ex2-s45-forward2-blocks-1-8-two-hosts.txt (and c_host_equality_15_threads_ex2_s45): forward 2 "
                     "blocks 1-8 computed on yyz2-c31u02 after forward 1 was read back from forward00.pt have the same "
                     "tensor sha256 as the unbroken computation on yyz2-d26u08",
         "loader": "match on the yyz2-c31u02 side (48168ddb4138...); the yyz2-d26u08 side ran e3c4f9ffd4f8...",
         "source": "match", "recipe": "match (float32, 15 threads)", "box": "yyz2-c31u02 on the resumed side: match",
         "reuse": "covers the read-back of a saved forward followed by the next forward (what forwards 1-3 of this restart "
                  "use), on eight blocks of one forward. It does not cover a resume inside a forward"},
        {"evidence": "the resumes of ex2-s46 inside forward 1 (resumes list)", "reuse": "none: no straight computation of "
         "the same blocks exists to compare with; the 15:37 PST one also changed the thread count"}],
    "not_claimed": [
        "no comparison of this render with an unbroken render of ex2-s45: none exists",
        "no byte equivalence of the whole render, of forward 4 or of the clip R with what an unbroken run would give",
        "no verdict on the arm; no A-R figure before the freeze over all six cases"],
    "after_the_restart": {
        "forward03.pt": "669d888a5ae4ac6251503c938cca8dcb0c61c2e414eac88e9c3a27fcc8aac0bd",
        "forward04.pt": "00a4d4b55125d1f060b1d355e30968ac8e767e5c096d4268057f895c55f620d7",
        "forward05.pt": "9b26ed65b3cf97cc855e676090af5133e295d50fc8e25df7f3df74f70835ab6f",
        "final-latents.pt": "68cb9d0029fbcffde9bbebeb5c0b959e09841c1e7ea3831a3050655acd082234 (file; tensor sha256 prefix "
                            "41d040cd9e9a6bfe), written 2026-12-16 09:45:54 PST",
        "clip_R": "pending at 10:32 PST 12-16: the decode runs since 09:45:54 PST; its export sha256 and the D-R "
                  "calibration rows go to rows/ex2-s45/ when it ends"},
}
tmp = P + ".tmp"
json.dump(m, open(tmp, "w"), indent=1); open(tmp, "a").write("\n"); os.replace(tmp, P)
print("bound", m["ex2_s45_restart_1"]["record"]["sha256"][:16], "resumes", len(m["resumes"]), "file", sha(P)[:16])
