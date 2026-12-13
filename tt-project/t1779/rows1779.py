"""t1779: my keyed and keys-unset Flash clips beside task 1762's clips of the same arm (hashes, seconds, stage split).

usage: rows1779.py [<my out dir> [<task 1762 out dir>]]
"""
import glob
import json
import sys

MINE = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/flash-keys/out"
REF = sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/flash-still/out"
# task 1762 (job t1762dg1-185436 and its keys-unset job): latent, frames, audio by (case, arm)
WANT = {
    ("st1", "stock"): ("42af507bced9dde1", "b4fda89f178c", "98d021dfb6"),
    ("st1", "T2"): ("1b2f8bea062435f3", "2f6c61037810", "41bef79742"),
    ("st1", "T3"): ("5058c47ff10d690e", "116cfb4ee987", "e3adaa6386"),
    ("ex4", "stock"): ("35ffd87b5c8e8ffa", "6cb321512a8f", "5faee5abc7"),
    ("ex4", "T2"): ("c27539a18dfc85ea", "ad022df179f8", "7debfdba2f"),
    ("ex4", "T3"): ("bb0ade1aeed576cd", "5757a7a4332f", "7b1982d675"),
}


def load(root):
    rows = []
    for p in sorted(glob.glob(root + "/*/results.jsonl")):
        rows += [json.loads(line) for line in open(p) if line.strip()]
    return [r for r in rows if not r.get("warm_up_clip") and r.get("seed") == 42 and r.get("forwards") == 6]


def arm(r):
    tok = r["clip"].rsplit("-s42", 1)[-1]
    if tok == "" and r.get("sol_schedule") is not None:
        return None  # every forward after the first sparse: an arm of task 1762, none of this task's
    return {"": "stock", "-d5": "stock", "-d2": "T2", "-d3": "T3"}.get(tok)


def how(r):
    tok = r["clip"].rsplit("-s42", 1)[-1]
    if r.get("sol_schedule") is None:
        return "keys unset"
    return "dense by H3_SOL_DENSE_JOB" if tok == "-d5" else "keyed"


def split(r):
    fs, st, m = r["forward_start_t"], r["step_t"], r["marks"]
    dense = r.get("sol_dense_set") or [True] * len(st)
    fw = [b - a for a, b in zip(fs, st)]
    parts = {
        "before forward 1": fs[0],
        "dense forwards": sum(t for t, d in zip(fw, dense) if d),
        "sparse forwards": sum(t for t, d in zip(fw, dense) if not d),
        "between forwards": sum(fs[i + 1] - st[i] for i in range(len(st) - 1)),
        "denoise tail": m["denoising:end"] - st[-1],
        "audio decode": m["audio:end"] - m["audio:start"],
        "video decode": m["vae:end"] - m["vae:start"],
    }
    parts["rest"] = r["call_s"] - sum(parts.values())
    n_d, n_s = sum(dense), len(dense) - sum(dense)
    per = "dense %.3f s x %d" % (parts["dense forwards"] / n_d, n_d)
    if n_s:
        per += ", sparse %.3f s x %d" % (parts["sparse forwards"] / n_s, n_s)
    return parts, per


mine, ref = load(MINE), load(REF)
ok = True
for r in mine:
    a = arm(r)
    if a is None or (r["case"], a) not in WANT:
        continue
    w = WANT[(r["case"], a)]
    got = (r["latent_sha256"][:16], r["frames_sha256"][:12], r["audio_sha256"][:10])
    eq = got == w
    ok &= eq
    secs = sorted(
        x["call_s"] for x in ref if x["case"] == r["case"] and arm(x) == a and x.get("dense_tail") in (None, 2, 3, 5)
    )
    rng = "%.2f-%.2f (n=%d)" % (secs[0], secs[-1], len(secs)) if secs else "none"
    print(
        "%-4s %-5s %-25s latent %s frames %s audio %s %s | %.2f s, task 1762 %s s, load1 %.1f"
        % (
            r["case"],
            a,
            how(r),
            *got,
            "EQUAL" if eq else "DIFFERS want %s" % (w,),
            r["call_s"],
            rng,
            r["host"]["load1"],
        )
    )
    if a == "T2" or how(r) == "keys unset":
        parts, per = split(r)
        print(
            "       split: "
            + ", ".join("%s %.3f" % kv for kv in parts.items())
            + " = %.3f; %s; export %.3f (outside)" % (r["call_s"], per, r.get("export_s") or 0)
        )
        print(
            "       marks: "
            + json.dumps(r["marks"])
            + " decode "
            + json.dumps(
                {
                    k: round(v, 3)
                    for k, v in r["decode_profile"].items()
                    if k in ("device", "readback", "blend", "host_prep", "upload")
                }
            )
        )
print("ALL EQUAL" if ok and mine else "NOT ALL EQUAL (or no rows)")
