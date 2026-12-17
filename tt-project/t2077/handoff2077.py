"""Task 2077: write the hand-off from the delivery texts of deliver2077.py.
Usage: python -I handoff2077.py <result.json> <ltx-rt-mac note id> <ROWS note: sent|refused-short>"""
import json
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
import deliver2077 as D  # noqa: E402

O = D.O


def main():
    dst, mac, rows_note = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    msg = (Path("/home/smarton/fasth3/data/t2077/out") / "message.txt").read_text().replace("@MACNOTE@", mac).rstrip("\n")
    assert "@" not in msg.split("\n")[0], msg.split("\n")[0]
    t = json.loads((O / "table.json").read_text())
    rows = t["rows"]
    n = len(rows)
    n_sync = sum(1 for r in rows if r.get("face_tracks") is not None)
    n_track = sum(1 for r in rows if r.get("lse_d") is not None)
    by = {(e["model_or_arm"], e["scene"]): e for e in json.loads((O / "summary.json").read_text())["by_model_and_scene"]}
    cal = [e for e in by.values() if e["calibration"] == "yes"]
    res = {
        "status": "done",
        "summary": (
            f"The table of CPU sound measures is delivered: {n} existing clips scored on blx04's CPUs with DNSMOS P.835, NISQA v2, ECAPA speaker cosine "
            f"against the voice reference, SyncNet LSE-D / LSE-C and FFmpeg ebur128 loudness, peak, full-scale samples and noise floor; no device job, "
            f"no render, public model files only, no token. Calibration rows (ErosMax web 8+3 and TT Console on four scenes, 5 seeds each, and the "
            f"served 8+3 clips of [task #2062](http://127.0.0.1:18701/#task=2062)) come first in the table. Lip sync ran on {n_sync} clips and found a face track on {n_track}; the scenes "
            f"with cartoon characters have no track and nothing was forced. The table went to ltx-rt-mac as note {mac}, filed in its inbox and taken on its Mac's next call (that project is stopped until "
            f"21 Dec; no answer is expected) and the ROWS note is {rows_note}. No verdict is given, as ordered; nothing goes to ltx-rt."),
        "message": msg,
        "no_push": "scoring scripts, tables and notes only; nothing goes to ltx-rt",
        "cells": {
            "calibration": f"done: {sum(e['n'] for e in cal)} calibration clips in {len(cal)} rows (ErosMax web 8+3 and TT Console on hedgehog, momo, "
                           "mallow, coffee; served 8+3 LCM on the streamer scene), first in table.txt",
            "quality-predictor": f"done: DNSMOS P.835 (SIG, BAK, OVRL, P.808) and NISQA v2 on all {n} clips; spectrograms of the lowest and highest "
                                 "clip read (look.json)",
            "speaker-similarity": "done: ECAPA cosine of the VAD-cut speech to the voice file on the 6 Flash voice clips (0.486 to 0.657) and the 2 "
                                  "extra clips (0.015, 0.047), with anchors (reference halves 0.765, other speakers 0.108 to 0.186, clips not given "
                                  "the voice -0.17 to 0.17)",
            "lip-sync": f"done: SyncNet LSE-D / LSE-C with S3FD on {n_sync} clips, a track on {n_track}; the 12 Flash clips of [task #2058](http://127.0.0.1:18701/#task=2058) all tracked; "
                        "no track marked on hedgehog, mallow and Console coffee, nothing forced",
            "loudness-noise": f"done: integrated loudness, peak, full-scale samples and noise floor on all {n} clips; the two extra clips read "
                              "-9.2 and -9.0 LUFS (the owner's agent read -9.2 and -9.1)",
        },
        "artifacts": [str(O / f) for f in ("table.txt", "table.csv", "table.json", "summary.json", "SHA256SUMS")] + [
            "/home/smarton/fasth3/tt-metal/tt-project/t2077/score2077.py", "/home/smarton/fasth3/tt-metal/tt-project/t2077/table2077.py",
            "/home/smarton/fasth3/tt-metal/tt-project/t2077/look.json", "/home/smarton/fasth3/tt-metal/tt-project/t2077/NOTES.md"],
        "metrics": {
            "clips_scored": n, "lip_sync_clips": n_sync, "lip_sync_with_track": n_track,
            "table_txt_sha256": D.sha("table.txt"), "table_json_sha256": D.sha("table.json"),
            "ltx_rt_mac_note": mac, "rows_note": rows_note,
            "speaker_cosine_reference_halves": 0.765,
        },
        "tried": [
            {"title": "fasth3-score for these scorers", "outcome": "rejected", "result": "it runs only VBench rows; one own process at nice 19 on cores "
             "16-31,48-63 under the 4-process cap was used instead, as the spec allows"},
            {"title": "DNSMOS P.835 and NISQA v2 both", "outcome": "kept", "result": "both install from public files; r = 0.52 between them on the speech clips"},
            {"title": "ECAPA speaker cosine with anchors", "outcome": "kept", "result": "reference halves 0.765; other speakers 0.108 to 0.186"},
            {"title": "SyncNet with S3FD, min face 100 px, min track 100 frames", "outcome": "kept", "result": f"{n_track} of {n_sync} clips tracked; none forced"},
        ],
        "context_gaps": [],
        "followups": [],
    }
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    tmp.rename(dst)
    print("wrote", dst, "message", len(msg), "chars")


if __name__ == "__main__":
    main()
