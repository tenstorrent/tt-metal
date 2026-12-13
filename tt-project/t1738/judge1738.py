"""judge1738.py <records folder> <measures.jsonl> <label>: the rows of task 1738's device pair (Flash first+last, served-length
prompt, padded 79872: head `n` with the table floor, base `b` without it, same noise, one job) and, per seed, rule lines 3 to 6
exactly as tt-project/t1713/judge1713w.py applies them: its `lines`, `split`, `outlier`, `load` and `measures` are imported
unchanged; only the pair letters, the arm's rung and the twin's hashes are this task's. Prints markdown. Changes nothing."""
import importlib.util
import os
import re
import sys

_spec = importlib.util.spec_from_file_location("judge1713w", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1713", "judge1713w.py"))
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)
J.RUNG = {"n": 79872}
J.TOKEN = re.compile(r"^(w?)([nbcqr]?)(ex4)s-n(\d+)-f(\d)-([eat])-s(\d+)$")
TWIN = ("4f8fb198efee2097", "1130b80fcce284ad")  # the lanes' record of ex4s-n243-f6-e-s44 at trees holding a3bcb6465a02
SEEDS = (44, 42, 43)
ARM = {"": "short prompt, head", "n": "served length, head (floor)", "b": "served length, base (no floor)", "c": "short prompt, base",
       "q": "portrait 768x1344, head", "r": "portrait 768x1344, base"}


def h(r, k):
    return str(r.get(k))[:16]


def same(a, b):
    return all(a.get(k) and a.get(k) == b.get(k) for k in ("latent_sha256", "frames_sha256"))


def main(folder, mpath, label):
    recs, m = J.load(folder, label), J.measures(mpath)
    timed = {n: r for n, r in recs.items() if not n.startswith("w")}
    print("| clip | arm | padded | rows | floor read | s a clip | first step | steady forward | stages | kernel builds | load | tree | latent | frames |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in sorted(recs.items(), key=lambda kv: kv[1].get("at", "")):
        st, first, steady, k = J.split(r)
        print("| %s%s | %s | %s | %s | %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            n, " (warm-up)" if n.startswith("w") else "", ARM.get(J.TOKEN.match(n).group(2), "?"), r.get("bucket"), r.get("request_rows"),
            r.get("floor_rows_run"), r["call_s"], first, steady, ", ".join("%s %s" % kv for kv in st.items()) or "-",
            r.get("programs_built"), round((r.get("host") or {}).get("load1", -1), 1), str(r.get("tree"))[:12], h(r, "latent_sha256"), h(r, "frames_sha256")))
    print()
    t = lambda letter, seed: timed.get("%sex4s-n243-f6-e-s%d" % (letter, seed))
    s = t("", 44)
    if s:
        eq = h(s, "latent_sha256").startswith(TWIN[0]) and h(s, "frames_sha256").startswith(TWIN[1])
        print("TWIN short prompt at 77824, seed 44: %s (latent %s, frames %s; the lanes' twin: %s, %s)" % (
            "BYTES_EQUAL" if eq else "DIFFERS", h(s, "latent_sha256"), h(s, "frames_sha256"), TWIN[0], TWIN[1]))
    for a, b, what in (("", "c", "short prompt at 77824, head against base"), ("r", "q", "portrait 768x1344 at 79872, head against base")):
        ra, rb = t(a, 44), t(b, 44)
        if ra and rb:
            print("BYTES %s: %s (floor read %s / %s; %.2f s / %.2f s)" % (what, "EQUAL" if same(ra, rb) else "DIFFER", rb.get("floor_rows_run") if b == "q" else ra.get("floor_rows_run"),
                  ra.get("floor_rows_run") if b == "q" else rb.get("floor_rows_run"), (rb if b == "q" else ra)["call_s"], (ra if b == "q" else rb)["call_s"]))
    verdicts, gains = [], []
    for seed in SEEDS:
        na, nb = "bex4s-n243-f6-e-s%d" % seed, "nex4s-n243-f6-e-s%d" % seed
        if na not in timed or nb not in timed:
            verdicts.append("VERDICT seed %d: no pair (a timed record is missing)" % seed)
            continue
        ra, rb = timed[na], timed[nb]
        ls = J.lines(na, nb, ra, rb, m, label, "n")
        print("\nPAIR head %s against base %s, seed %d%s" % (nb, na, seed, " (clips equal by bytes)" if same(ra, rb) else ""))
        for i, ok, txt in ls:
            print("  line %d: %s: %s" % (i, "not measured" if ok is None else "held" if ok else "MISSED", txt))
        for nm, r in ((na, ra), (nb, rb)):
            st, first, steady, k = J.split(r)
            rest = sum(v for kk, v in st.items())
            print("  reconcile %s: first step ends at %s s + %s s x %d forwards after it = %.2f s of steps; stages %s (sum %.2f s); whole clip %.2f s" % (
                nm, first, steady, k - 1, (first or 0) + (steady or 0) * (k - 1), ", ".join("%s %s" % kv for kv in st.items()) or "-", rest, r["call_s"]))
        pics = [ok for i, ok, _ in ls if i >= 3]
        pic = "picture lines 3 to 6 not all measured" if None in pics else "picture lines 3 to 6 held" if all(pics) else "picture lines MISSED: %s" % ", ".join(str(i) for i, ok, _ in ls if i >= 3 and ok is False)
        void = [x for x in (
            "first of its kind in the process: %s" % ", ".join(n for n in (na, nb) if timed[n].get("first_of_kind_in_process") is not False),
            "a forward stands out by over 15%%: %s" % ", ".join(n for n in (na, nb) if J.outlier(timed[n])),
            "kernel builds not 0: %s" % ", ".join(n for n in (na, nb) if timed[n].get("programs_built") != 0)) if not x.endswith(": ")]
        d = ra["call_s"] - rb["call_s"]
        if not void:
            gains.append(d)
        verdicts.append("VERDICT seed %d: head %.2f s against base %.2f s a clip (%+.2f s), steady forward %s s against %s s; %s; %s" % (
            seed, rb["call_s"], ra["call_s"], -d, J.split(rb)[2], J.split(ra)[2],
            "VOID (%s)" % "; ".join(void) if void else "gain of 0.3 s or more" if d >= 0.3 else "NO GAIN (under 0.3 s)", pic))
    print()
    print("\n".join(verdicts))
    if gains:
        print("SECONDS over %d seed(s): head faster by %.2f s a clip on average (least %.2f s)" % (len(gains), sum(gains) / len(gains), min(gains)))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
