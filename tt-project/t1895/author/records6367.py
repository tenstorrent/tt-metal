#!/usr/bin/env python3
"""records6367.py: write the records of the block equality tests and of the ex2 thread and host history into
MANIFEST-ADDITIONS.json (key order_6367_records). Run again whenever test6367/RESULTS, state/ex2-s46/BACK or
state/ex2-s45/MOVED has changed: it rewrites that key only. No threshold, rule or frozen file is touched."""
import json, os, re, sys
A = "/home/smarton/fasth3/data/t1895-author"
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANIFEST-ADDITIONS.json")
m = json.load(open(P))
res, own, state = {}, {}, {}
for line in open(A + "/test6367/RESULTS"):
    w = line.split()
    if not w:
        continue
    kv = dict(x.split("=", 1) for x in w if "=" in x and not x.startswith("("))
    if w[0] in ("OK", "FAIL"):
        res[w[1] + " " + w[2]] = {"line": w[0], **{k: kv.get(k) for k in ("host", "cpus", "threads", "loop", "forward00", "block", "tensor_sha256", "file_sha256", "seconds", "ended")}}
        if w[0] == "FAIL":
            res[w[1] + " " + w[2]]["why"] = line.strip()[:300]
    elif w[0] == "OWN":
        own[w[1]] = {k: kv.get(k) for k in ("host", "block", "tensor_sha256", "file_sha256")}
        own[w[1]]["render_lines"] = line.split("|", 1)[1].strip()[:400] if "|" in line else ""
    elif w[0] == "STATE":
        state[w[1]] = kv.get("sha256")
def t(k):
    return (res.get(k) or {}).get("tensor_sha256")
def cmp(a, b):
    return None if not a or not b else ("equal" if a == b else "differ")
rd = lambda p: open(p).read().strip() if os.path.exists(p) else None
rec = {
    "why": "ltx-rt-mac's note facac4c1c6baf89c and the coordinator's decision of 2026-12-15 15:55 PST: the ex2 pair keeps its 15-thread recipe unless a block computed with 15 and with 30 threads is equal byte for byte",
    "test": "block 1 of forward 2 computed on yyz2-c31u02 from the render's own saved forward-1 state (forward00.pt), by the render's own command line (author/blocktest6367.sh, author/test6367.sh); compared: sha256 of the block's output tensor",
    "forward_states": state, "test_blocks": res, "source_box_own_blocks": own,
    "a_15_vs_30_threads_same_state_same_box": cmp(t("ex2-s46 t15"), t("ex2-s46 t30")),
    "host_equality_30_threads_ex2_s46": cmp(t("ex2-s46 t30"), (own.get("ex2-s46") or {}).get("tensor_sha256")),
    "c_host_equality_15_threads_ex2_s45": cmp(t("ex2-s45 t15"), (own.get("ex2-s45") or {}).get("tensor_sha256")),
    "identities": {
        "equal_on": ["yyz2-d26u08", "yyz2-c31u02"], "read": "2026-12-15 16:07 PST",
        "python": "3.10.12", "torch": "2.14.0+cpu",
        "site_packages_dist_list_sha256": "d435727c0595d4b2ee82177751fb7fa2da761a3bb931c3308e72c38678e0256d (51 packages)",
        "libtorch_cpu.so": "608d3f889f368ae66591b0abf06da03cf33330411a30c810d4f2008620e7c60c",
        "libgomp.so.1": "dcb9bd5cc517b0a23cf5923864abeee11ee00ba11abe9b3089388f50f7ba4628",
        "author_source_py_tree_sha256": "62c88e08570128a5eece7271c7d244c94f51cc42bbc04942c2f9880de166adc3 (11 files; commit file reads dc67ea77)",
        "ref1517.py": "48168ddb413863fc8aff85d14280a4af5d492157fbdd688709e62bf86c3e8692",
        "job1895a.sh": "c6754461a10382f63f3a69795c916a2c2ce7f04eb4da42b10b49828d5c62923d",
        "SEED-ex2.sha256": "bd827327d9a1f0c2b115094a9291ef8c87fbcc2ebfb0824b40a76ce4da7cf5d0",
        "noise-s45.sha256": "f95bf32b078ef58740a324b83a6a620455e42ea1b186aaeaebac9a0a440b80ef",
        "noise-s46.sha256": "6558a1e1e6822b113d7ada6a2fb3894f36cc84abddcb7fa93931e94bd11291de",
        "cpu": "AMD EPYC 9354P 32-Core, kernel 6.8.0-106-generic (both boxes)",
        "staged files": "checked against each box's MANIFEST.sha256 by job1895a.sh at every start",
    },
    "cases": {
        "ex2-s45": {
            "threads": "15 throughout (CPUS 0,3-16), no change",
            "host": "yyz2-d26u08 throughout unless state/ex2-s45/MOVED below says otherwise",
            "resume_provenance": "resume_proof above (block 2 of forward 1 equal straight and after a resume, 15 threads, same box)",
            "moved": rd(A + "/state/ex2-s45/MOVED"),
        },
        "ex2-s46": {
            "threads_before": "15 throughout (CPUS 17-31): forward 1 blocks 1-45, up to 2026-12-15 15:35:53 PST",
            "change": "2026-12-15 15:37:15 PST, same box (yyz2-d26u08), from blockstate-f1-b45.pt: 15 threads up to the loop's first input, 30 from block 46 of forward 1 on (CPUS 17-31,49-63), job ref-ex2-s46x",
            "boundary": "forward 1, after block 45",
            "checkpoint": {"file": "blockstate-f1-b45.pt", "file_sha256": "7068d2d6a08b53f202ca390a330837f01eac459ca43372539da7f09295425162", "tensor_sha256": "c0a79d9d645243fd116ba4df66de3929981b9dd3e00d5d42c513731d1eabcacb", "kept_as": "yyz2-d26u08:/mnt/raid/smarton/fasth3-t1895/keep6367/ex2-s46/"},
            "mixed_thread_forward_1": "forward00.pt sha256 %s (blocks 1-45 with 15 threads, 46-50 with 30; ended 15:57:57 PST)" % state.get("ex2-s46"),
            "back_to_15_threads": rd(A + "/state/ex2-s46/BACK"),
        },
    },
    "calibration": "D-R calibration rows carry the recipe of the reference they were made against; none made against a 30-thread or mixed-thread ex2 reference exists (no ex2 reference has ended)",
    "rule_and_thresholds": "not touched",
}
m["order_6367_records"] = rec
r = m["render_tool"]["order_6367"]
r["renders"] = ["ex2-s46 from block 46 of forward 1 (30 loop threads), 2026-12-15 15:37 PST; see order_6367_records for what became of it", "ex2-s45: no thread change"]
tmp = P + ".tmp"
json.dump(m, open(tmp, "w"), indent=1); open(tmp, "a").write("\n"); os.replace(tmp, P)
print({k: rec[k] for k in ("a_15_vs_30_threads_same_state_same_box", "host_equality_30_threads_ex2_s46", "c_host_equality_15_threads_ex2_s45")})
