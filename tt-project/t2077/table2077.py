"""Task 2077: merge the rows of score2077.py into one table.
Usage: python -I table2077.py   (reads rows-*.jsonl in /home/smarton/fasth3/private/t2077-sound-scores, writes table.csv, table.json,
table.txt and SHA256SUMS there; prints table.txt).  No verdict: the table only carries measures."""
import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

O = Path("/home/smarton/fasth3/private/t2077-sound-scores")
D = Path("/home/smarton/fasth3/data/t2077")
T = Path(__file__).resolve().parent
HEAD = "CPU sound measures; no verdict of FastH3; calibration rows = served 8+3 and TT Console"

SCENES = {
    "hedgehog": ("hedgehog", "3D cartoon animals, two speakers"), "hh": ("hedgehog", "3D cartoon animals, two speakers"),
    "momo": ("momo", "human woman, streamer"), "mallow": ("mallow", "2D anime girl"), "coffee": ("coffee", "human barista, no speech"),
}
ARMS = {
    "master-erosmax-web": ("ErosMax web, served 8+3", True), "master-console": ("TT Console", True),
    "master-erosmax-fast": ("ErosMax fast", False), "master-mystic": ("Mystic", False),
    "t2062-srv": ("ErosMax 8+3 LCM as served (t2062 job 1)", True), "t2062-fast31a": ("ErosMax fast 3+1 Euler as served (t2062 job 1)", False),
    "t2062-e41": ("ErosMax 4+1 Euler (t2062 job 1)", False), "t2062-e51": ("ErosMax 5+1 Euler (t2062 job 1)", False),
    "t2058-ovd-vo-n243-v": ("Flash 6 fwd dense, first+last + voice (t2058)", False),
    "t2058-ovc-vo-n243-v": ("Flash 6 fwd Sol sparse tau 1.25, first+last + voice (t2058)", False),
    "t2058-ovd-vo-n243-r": ("Flash 6 fwd dense, picture references, no voice (t2058)", False),
    "t2058-ovc-vo-n243-r": ("Flash 6 fwd Sol sparse tau 1.25, picture references, no voice (t2058)", False),
    "extra-t2069-control": ("EXTRA Flash dense first+last + voice (job 432 control)", False),
    "extra-t2069-coarse": ("EXTRA Flash C2S coarse-only first+last + voice (job 432 coarse)", False),
}
MEASURES = {
    "loudness-noise": {
        "what": "FFmpeg ebur128 integrated loudness (LUFS, BS.1770 gating) of the 32 kHz stereo sound; sample peak; samples over 1.0 and at or over "
                "full scale (raw float sound where a .audio.npy exists, else the decoded AAC track); side against mid in dB; noise floor = 10th "
                "percentile of 50 ms frame levels (dBFS), and the level of the stretches Silero VAD calls non-speech.",
        "validated_on": "BS.1770 / R128 is a programme loudness standard; nothing here is a learned model except the VAD cut.",
        "limits": "The mp4 clips (master cases) carry AAC, so their clipped-sample counts are after the encoder; a noise floor from under 0.5 s "
                  "of quiet is a weak number (vad_quiet_s is in the row); in scenes with room sound the 'floor' is that room sound.",
    },
    "quality-predictor": {
        "what": "DNSMOS P.835 (sig_bak_ovr.onnx: SIG, BAK, OVRL; model_v8.onnx: P.808 MOS), 16 kHz mono, 9.01 s windows hopped 1 s, mean and "
                "minimum over windows (clips under 9.01 s are looped as the authors' script does). NISQA v2 (nisqa.tar: MOS, noisiness, "
                "discontinuity, coloration, loudness), channel mean, resampled to 48 kHz by its own loader.",
        "validated_on": "DNSMOS: human P.835 ratings of noisy and noise-suppressed real speech of the DNS Challenge, 16 kHz. NISQA: human ratings "
                        "of telephone and VoIP speech with codec, packet loss and noise, 48 kHz.",
        "limits": "Speech only, one talker, natural voices: neither was validated on generated speech, on music or effects, or on clips with no "
                  "speech (the coffee scene has none: its rows sit at the bottom of both scales for that reason). 1-5 scales; DNSMOS sees "
                  "nothing above 8 kHz.",
    },
    "speaker-similarity": {
        "what": "ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) embedding cosine between the clip's speech and the voice reference file given to "
                "the clip; both cut with Silero VAD at 16 kHz mono. Also per VAD stretch of 1 s or more [start s, length s, cosine], the "
                "clip's halves, and spk_cos_not_given: the same cosine for clips that were given no voice (calibration and picture-reference "
                "clips).  Anchors are in table.json.",
        "validated_on": "VoxCeleb1/2 speaker verification (human interview speech, 16 kHz); its usual same-speaker threshold on VoxCeleb sits "
                        "near 0.25.",
        "limits": "Human speech of 2 s or more; a clip with two speakers gives one mixed embedding (hence the per-stretch values); cartoon or "
                  "pitched voices are outside its training data.",
    },
    "lip-sync": {
        "what": "SyncNet (joonson/syncnet_python, syncnet_v2.model): LSE-D = minimum over +-15 frame offsets of the mean audio-video feature "
                "distance, LSE-C = median of that curve minus the minimum, on the longest face track. Face detector S3FD (sfd_face.pth) at "
                "facedet_scale 0.25, min_face_size 100 px, min_track 100 frames, the repo's 224x224 face-track crop at crop_scale 0.40; 24 fps "
                "clips resampled to 25 fps by the repo's pipeline; the sound is the clip's own (raw where it exists).",
        "validated_on": "Real human talking faces (BBC video, LRS2); as LSE-C / LSE-D it is the Wav2Lip measure, where real LRS2 video reads "
                        "about LSE-D 6.7 and LSE-C 7.8.",
        "limits": "Human frontal faces with one visible speaker. A row with face 'no track' has no value. Where S3FD did track a cartoon or "
                  "animal face the value is in the row with speaker_kind saying so: it is outside what SyncNet was validated on, and "
                  "nothing was forced.",
    },
}


ARM_NOTES = {
    "master cases (/home/smarton/chat-run/master-1217)": "erosmax-web = ErosMax as the web serves it, 8 small + 3 full forwards; console = TT Console's "
        "clips; erosmax-fast = ErosMax fast recipe; mystic = Mystic. Scenes: hedgehog (3D cartoon hedgehog and rabbit, two speakers), momo (human-looking "
        "woman streamer), mallow (2D anime cat-girl, 5 s clips), coffee (human barista, no speech). Seeds 42-46. Sound = the mp4's AAC track.",
    "t2062 job 1": "ErosMax v1t with the learned upscaler, first + last picture, 10 s 243 frames 1344x768, a human woman streamer on a webcam with one "
        "spoken line; srv = 8 small + 3 full LCM as served, fast31a = fast 3 small + 1 full Euler as served, e41 = 4 + 1 Euler, e51 = 5 + 1 Euler.",
    "t2058 (rows of task 2064)": "HyperFlow-Flash, 6 forwards, 243 frames = 10 s, 1344x768, a man in a studio says one line; ovd = Sol sparse attention "
        "off (dense), ovc = Sol sparse attention on (tau 1.25, no dense steps or layers); -v = first + last pictures with voice.wav as the sound "
        "reference, -r = the two pictures as picture references and no voice reference.",
    "extra (t2069, blx04 job 432)": "HyperFlow-Flash first + last with a voice, 6 forwards, seed 42, 10 s, hedgehog garden-centre scene with two "
        "cartoon speakers; control = dense with C2S off, coarse = MINIMAX_H3_FLASH_C2S=coarse (the first 2 forwards on the coarse grid; coarse-only, "
        "not the full C2S form).",
}


def rows_of(name):
    p = O / name
    return {json.loads(l)["label"]: json.loads(l) for l in open(p)} if p.exists() else {}


def meta(label):
    arm = next(k for k in sorted(ARMS, key=len, reverse=True) if label.startswith(k + "-"))
    rest = label[len(arm) + 1:].split("-")
    seed = int(rest[-1][1:])
    if arm.startswith("master"):
        scene, kind = SCENES[rest[0]]
    elif arm.startswith("t2062"):
        scene, kind = "streamer first+last", "human woman, webcam"
    elif arm.startswith("t2058"):
        scene, kind = "vo", "human man, studio"
    else:
        scene, kind = "hedgehog packet", "3D cartoon animals, two speakers"
    return ARMS[arm][0], ARMS[arm][1], scene, kind, seed


COLS = ["label", "calibration", "model_or_arm", "scene", "speaker_kind", "seed", "sound_source", "sec",
        "lufs", "peak_dbfs", "over_1.0", "at_or_over_full_scale", "side_mid_db", "noise_floor_dbfs", "noise_floor_vad_dbfs", "vad_speech_s", "vad_quiet_s",
        "dnsmos_sig", "dnsmos_bak", "dnsmos_ovr", "dnsmos_p808", "dnsmos_ovr_min", "windows",
        "nisqa_mos", "nisqa_noisiness", "nisqa_discontinuity", "nisqa_coloration", "nisqa_loudness",
        "voice_ref_given", "spk_cos", "spk_cos_halves", "spk_cos_segments", "spk_cos_not_given", "clip_speech_s",
        "face", "face_tracks", "track_frames", "lse_d", "lse_c", "sync_offset_frames", "face_half_size_px"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f(v, n=1, w=6):
    return ("-" if v is None else f"{v:.{n}f}").rjust(w)


def main():
    inv = [l.rstrip("\n").split("\t") for l in open(T / "inventory.tsv")][1:]
    loud, dns, nis, spk, flo, syn = (rows_of(f"rows-{m}.jsonl") for m in ("loud", "dnsmos", "nisqa", "spk", "spk-floor", "sync"))
    rows = []
    for label, group, audio, video, ref in inv:
        arm, cal, scene, kind, seed = meta(label)
        r = {"label": label, "calibration": "yes" if cal else "no", "model_or_arm": arm, "scene": scene, "speaker_kind": kind, "seed": seed,
             "sound_source": "raw float (.audio.npy)" if audio.endswith(".npy") else "mp4 AAC track", "voice_ref_given": "no" if ref == "-" else "yes"}
        for src in (loud, dns, nis):
            r.update({k: v for k, v in src.get(label, {}).items() if k in COLS})
        s = spk.get(label, {})
        r.update({k: s.get(k) for k in ("spk_cos", "spk_cos_halves", "spk_cos_segments") if k in s})
        r["clip_speech_s"] = s.get("clip_speech_s", flo.get(label, {}).get("clip_speech_s"))
        r["spk_cos_not_given"] = flo.get(label, {}).get("spk_cos")
        y = syn.get(label)
        if y:
            r.update({k: y.get(k) for k in ("face", "face_tracks", "track_frames", "lse_d", "lse_c", "face_half_size_px")})
            r["sync_offset_frames"] = y.get("offset")
        else:
            r["face"] = "not run"
        rows.append(r)
    order = {"yes": 0, "no": 1}
    rows.sort(key=lambda r: order[r["calibration"]])  # calibration rows first; the inventory order is kept inside each part
    anchors = {k[len("ANCHORS:"):]: v for k, v in spk.items() if k.startswith("ANCHORS:")}
    files = {}
    for p in sorted((D / "dl").glob("*/*")):
        if p.is_file() and p.parent.name in ("dnsmos", "nisqa-weights", "ecapa", "syncnet-weights", "anchor-speakers", "dnsmos-code", "nisqa-code", "syncnet-code", "vad"):
            files[f"{p.parent.name}/{p.name}"] = sha(p)
    for p in sorted((D / "venv/lib/python3.10/site-packages/silero_vad/data").glob("silero_vad.*")):
        files[f"pip silero-vad/{p.name}"] = sha(p)
    urls = (D / "dl/URLS.txt").read_text().splitlines()
    import importlib.metadata as im

    vers = {}
    for k in ("torch", "torchaudio", "onnxruntime", "librosa", "numpy", "scipy", "speechbrain", "silero-vad", "opencv-python-headless", "scenedetect",
              "python_speech_features", "pandas"):
        try:
            vers[k] = im.version(k)
        except im.PackageNotFoundError:
            pass

    with open(O / "table.csv", "w", newline="") as fh:
        fh.write("# " + HEAD + "\n")
        w = csv.DictWriter(fh, COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else ("" if v is None else v)) for k, v in r.items()})
    look = json.load(open(T / "look.json")) if (T / "look.json").exists() else {}
    json.dump({"head": HEAD, "measures": MEASURES, "arms": ARM_NOTES, "look": look, "speaker_anchors": anchors, "tools": vers, "ffmpeg": "4.4.2 (ebur128, decode, mux)",
               "model_files_sha256": files, "download_urls": urls,
               "commands": ["score2077.py loud|dnsmos|nisqa|spk|sync inventory.tsv rows-<measure>.jsonl", "score2077.py spk inv-spk-floor.tsv rows-spk-floor.jsonl",
                            "score2077.py sync inv-sync.tsv rows-sync.jsonl", "table2077.py"],
               "rows": rows}, open(O / "table.json", "w"), indent=1)

    out = [HEAD, "", "Per clip. LUFS = integrated loudness; pk = sample peak dBFS; clip = samples at or over full scale; flr = noise floor dBFS "
           "(10th percentile of 50 ms frames); flrq = level of the stretches the VAD calls non-speech (any non-speech sound counts); DNSMOS SIG BAK OVRL; NISQA MOS and noisiness (5 = none); "
           "spk = cosine to the given voice, in () to a voice the clip was NOT given; LSE-D (lower = closer) / LSE-C (higher = closer), "
           "'no track' = no face track of 100 frames.", ""]
    hdr = f"{'clip':34} {'LUFS':>6} {'pk':>6} {'clip':>5} {'flr':>6} {'flrq':>6}  {'SIG':>4} {'BAK':>4} {'OVR':>4}  {'NISQ':>4} {'nois':>4}  {'spk':>8}  {'LSE-D':>6} {'LSE-C':>6}"
    last = None
    for r in rows:
        key = (r["calibration"], r["model_or_arm"])
        if key != last:
            out += ["", ("CALIBRATION: " if r["calibration"] == "yes" else "") + r["model_or_arm"], hdr]
            last = key
        if r["voice_ref_given"] == "yes":
            sp = f(r.get("spk_cos"), 3, 8)
        elif r["label"] not in flo:
            sp = " " * 8
        else:
            sp = ("(no sp)" if r.get("spk_cos_not_given") is None else "(" + f(r.get("spk_cos_not_given"), 3, 0) + ")").rjust(8)
        sy = f"{f(r.get('lse_d'), 2)} {f(r.get('lse_c'), 2)}" if r.get("face") == "track" else f"{r.get('face', 'not run'):>13}"
        nm = f"{r['scene']} s{r['seed']}" + (f" [{r['speaker_kind'].split(',')[0]}]" if r["scene"] in ("hedgehog", "mallow", "hedgehog packet", "coffee") else "")
        out.append(f"{nm:34} {f(r.get('lufs'))} {f(r.get('peak_dbfs'))} {r.get('at_or_over_full_scale', 0):>5} {f(r.get('noise_floor_dbfs'))} {f(r.get('noise_floor_vad_dbfs'))}  "
                   f"{f(r.get('dnsmos_sig'), 2, 4)} {f(r.get('dnsmos_bak'), 2, 4)} {f(r.get('dnsmos_ovr'), 2, 4)}  {f(r.get('nisqa_mos'), 2, 4)} {f(r.get('nisqa_noisiness'), 2, 4)}  {sp}  {sy}")
    out += ["", "By model or arm and scene: mean over seeds (min to max).", f"{'model or arm | scene':72} {'n':>2} {'LUFS':>18} {'flr':>6} {'OVR':>16} {'NISQA':>16} {'spk':>20} {'LSE-D':>16} {'LSE-C':>16} {'tracks':>6}"]

    def ms(v, n=2):
        v = [x for x in v if x is not None]
        return "-" if not v else f"{v[0]:.{n}f}" if len(v) == 1 else f"{st.mean(v):.{n}f} ({min(v):.{n}f} to {max(v):.{n}f})"

    groups = {}
    for r in rows:
        groups.setdefault((r["calibration"], r["model_or_arm"], r["scene"]), []).append(r)
    summary = []
    for (cal, arm, scene), g in groups.items():
        spv = [r.get("spk_cos") if r["voice_ref_given"] == "yes" else r.get("spk_cos_not_given") for r in g]
        tr = [r for r in g if r.get("face") == "track"]
        ran = [r for r in g if r.get("face") in ("track", "no track")]
        s = {"calibration": cal, "model_or_arm": arm, "scene": scene, "n": len(g), "lufs": ms([r.get("lufs") for r in g], 1),
             "floor": ms([r.get("noise_floor_dbfs") for r in g], 1).split(" ")[0], "dnsmos_ovr": ms([r.get("dnsmos_ovr") for r in g]),
             "nisqa_mos": ms([r.get("nisqa_mos") for r in g]), "spk": ms(spv, 3), "spk_given": g[0]["voice_ref_given"],
             "lse_d": ms([r.get("lse_d") for r in tr]), "lse_c": ms([r.get("lse_c") for r in tr]), "tracks": f"{len(tr)}/{len(ran)}" if ran else "-"}
        summary.append(s)
        spt = s["spk"] if s["spk_given"] == "yes" or s["spk"] == "-" else "(" + s["spk"].split(" ")[0] + ")"
        out.append(f"{('CAL ' if cal == 'yes' else '    ') + arm + ' | ' + scene:72} {len(g):>2} {s['lufs']:>18} {s['floor']:>6} {s['dnsmos_ovr']:>16} {s['nisqa_mos']:>16} {spt:>20} "
                   f"{s['lse_d']:>16} {s['lse_c']:>16} {s['tracks']:>6}")
    out += ["", "Speaker anchors (cosine to the reference voice file; both reference files of the voice clips are the same file):"]
    for k, a in anchors.items():
        out.append(f"  {k}: half against half {a['ref_half_vs_half_cos']}; other speakers {a['other_speakers']}")
    json.dump({"head": HEAD, "by_model_and_scene": summary}, open(O / "summary.json", "w"), indent=1)
    (O / "table.txt").write_text("\n".join(out) + "\n")
    names = ["table.csv", "table.json", "table.txt", "summary.json"] + sorted(p.name for p in O.glob("rows-*.jsonl"))
    (O / "SHA256SUMS").write_text("".join(f"{sha(O / n)}  {n}\n" for n in names))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
