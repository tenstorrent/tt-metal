"""Task 1744: the rows of the kept-encoder check from the copies on the project host.

python3 judge1744.py [data folder]   (default /home/smarton/fasth3/data/t1744)
Per model (lx, eros) and arm (a: tree default, b: keep_audio_encoder=False): the tree, whether the encoder was kept,
the count of 'load-cache MiniMaxH3AudioEncoder' lines in the arm's run log, seconds and host load per clip, and
whether each clip's picture file (mp4) and sound array (npy) are equal by bytes between the arms.
"""
import hashlib
import json
import pathlib
import sys

D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1744")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load1(r):
    h = r.get("host")
    return h.get("load1", h.get("load")) if isinstance(h, dict) else None


def arm(m, a):
    o = D / "out" / f"{m}-{a}"
    if not (o / "done").exists():
        print(f"{m}-{a}: not done")
        return None
    rows = [json.loads(line) for line in (o / "results.jsonl").read_text().splitlines() if line.strip()]
    log = (o / "run.log").read_text(errors="replace")
    loads = log.count("load-cache MiniMaxH3AudioEncoder")
    ml = next(r for r in rows if r.get("event") == "model_load")
    print(
        f"{m}-{a}: tree {str(ml.get('tree'))[:12]} keep_arm {ml.get('keep_arm')} keep_audio_encoder "
        f"{ml.get('keep_audio_encoder')} audio_encoder_kept {ml.get('audio_encoder_kept')} forwards {ml.get('forwards')} "
        f"load {ml.get('create_s')} s, encoder loads in the log {loads}, pids {sorted({r.get('pid') for r in rows if r.get('pid')})}"
    )
    for r in rows:
        if r.get("event") and r["event"] not in ("model_load", "ladder", "end"):
            print(f"  {r['event']}: " + json.dumps({k: v for k, v in r.items() if k not in ("at", "job", "label", "mode", "event", "pid")})[:300])
        if r.get("name"):
            print(
                f"  clip {r['name']}: {r.get('total_s')} s, voice_new {r.get('voice_new')}, ref_audio_rows {r.get('ref_audio_rows')}, "
                f"audio_encoder_kept {r.get('audio_encoder_kept')}, load1 {load1(r)}"
            )
    files = sorted(p.relative_to(o).as_posix() for p in list(o.glob("clips/*.mp4")) + list(o.glob("wav/*.npy")))
    return {"loads": loads, "kept": ml.get("audio_encoder_kept"), "files": {f: sha(o / f) for f in files}, "clips": sum(1 for r in rows if r.get("name"))}


for m in ("lx", "eros"):
    A, B = arm(m, "a"), arm(m, "b")
    if not (A and B):
        print(f"VERDICT {m}: NOT RUN")
        continue
    names = sorted(set(A["files"]) | set(B["files"]))
    eq = [f for f in names if A["files"].get(f) == B["files"].get(f)]
    for f in names:
        print(f"  {f}: a {str(A['files'].get(f))[:16]} b {str(B['files'].get(f))[:16]} {'equal' if f in eq else 'DIFFERS'}")
    same = len(eq) == len(names) == 6
    arms_differ = A["kept"] is True and B["kept"] is False and A["loads"] == 1 and B["loads"] > 1
    print(
        f"VERDICT {m}: {'PASS' if same and arms_differ else 'DIFFERS' if not same else 'BYTES EQUAL, LOAD COUNTS NOT AS EXPECTED'}: "
        f"{len(eq)} of {len(names)} files equal; encoder loads a {A['loads']} b {B['loads']} (clips with sound: {A['clips']}); kept a {A['kept']} b {B['kept']}"
    )
