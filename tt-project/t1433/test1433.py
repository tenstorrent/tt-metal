#!/usr/bin/env python3
"""t1433: post1433.py against made-up VBench rows in a temp folder (no real note, no real file touched).
usage: test1433.py   (prints one line per case; exit 0 when every case behaves as expected)"""
import json
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.realpath(__file__))
SC = {"motion": "mo-mot", "hedgehog": "hh-hht"}
ARMS = {"D": "f4-eu", "L": "f4-lr", "T": "f3r1-2e"}
SEEDS = (44, 42, 43)


def make(root, delta, drop=None, none=None):
    """delta[(scene, arm)] = imaging_quality of the arm minus D; drop / none = one (scene, arm, seed) to leave out"""
    os.makedirs(f"{root}/vb", exist_ok=True)
    for scene, pre in SC.items():
        for arm, tok in ARMS.items():
            for i, seed in enumerate(SEEDS):
                if (scene, arm, seed) == drop:
                    continue
                iq = 0.62 + 0.01 * i + (0.0 if arm == "D" else delta.get((scene, arm), 0.0))
                row = {"tag": f"x-{pre}-{tok}-s{seed}", "subject_consistency": 0.88 + 0.001 * i,
                       "background_consistency": 0.91, "imaging_quality": iq}
                if (scene, arm, seed) == none:
                    del row["subject_consistency"]
                with open(f"{root}/vb/{pre}-10-{tok}-s{seed}-raw.log", "w") as f:
                    f.write("some log line\nVB " + json.dumps(row) + "\n")


def run(root, args=(), ttp="true"):
    env = dict(os.environ, T1433_RES=root, T1433_STATE=f"{root}/state", T1433_TTP=ttp, TTP_RESULT=f"{root}/out/result.json")
    return subprocess.run([sys.executable, f"{HERE}/post1433.py", *args], env=env, capture_output=True, text=True)


def main():
    bad = 0
    cases = [
        ("all hold", {}, {}, 0, {"motion-T": "holds", "motion-L": "holds"}),
        ("T motion at -0.02", {("motion", "T"): -0.02}, {}, 0, {"motion-T": "miss", "hedgehog-T": "holds"}),
        ("T motion between", {("motion", "T"): -0.007}, {}, 0, {"motion-T": "miss"}),
        ("T hedgehog between", {("hedgehog", "T"): -0.007}, {}, 0, {"hedgehog-T": "holds"}),
        ("L motion at -0.03", {("motion", "L"): -0.03}, {}, 0, {"motion-L": "low", "motion-T": "holds"}),
        ("one clip missing", {}, {"drop": ("hedgehog", "T", 43)}, 3, None),
        ("one value missing", {}, {"none": ("motion", "L", 42)}, 4, None),
    ]
    for name, delta, kw, want_rc, want in cases:
        with tempfile.TemporaryDirectory(prefix="t1433-") as root:
            make(root, delta, **kw)
            dry = run(root, ["--dry"])
            got = run(root)
            again = run(root)
            ok = got.returncode == want_rc and dry.returncode == want_rc
            notes = []
            if want_rc == 0 and ok:
                res = json.load(open(f"{root}/out/result.json"))
                rule = res["metrics"]["rule_ii"]
                ok = all(rule[k] == v for k, v in want.items()) and res["status"] == "done" and res["no_push"]
                notes = sorted(f for f in os.listdir(f"{root}/state/notes") if f.endswith(".txt"))
                lens = [len(open(f"{root}/state/notes/{f}").read().strip()) for f in notes]
                ok = ok and max(lens) < 1100 and "0 of" in again.stdout and not os.path.exists(f"{root}/table-vb.txt.tmp")
                ok = ok and ("MISS rows" in open(f"{root}/state/notes/motion1.txt").read()
                             + open(f"{root}/state/notes/motion2.txt").read()) == (rule["motion-T"] == "miss")
                name += f" (notes {lens})"
            print(("ok   " if ok else "BAD  ") + name + f": rc {got.returncode}, {got.stdout.strip().splitlines()[-1][:150]}")
            bad += not ok
        # a failing ttp note must stop the pass with rc 5 and leave no hand-off
    with tempfile.TemporaryDirectory(prefix="t1433-") as root:
        make(root, {})
        got = run(root, ttp="false")
        ok = got.returncode == 5 and not os.path.exists(f"{root}/out/result.json")
        print(("ok   " if ok else "BAD  ") + f"note fails: rc {got.returncode}, {got.stdout.strip()[:120]}")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
