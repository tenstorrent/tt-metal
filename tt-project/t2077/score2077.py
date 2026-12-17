"""Task 2077: CPU sound measures on existing clips.  No device, no render.  Run with the task venv, always `-I`:
  V=/home/smarton/fasth3/data/t2077/venv/bin/python; S=tt-project/t2077/score2077.py
  loudness+noise floor : taskset -c 16-31,48-63 nice -n 19 $V -I $S loud    INV.tsv OUT.jsonl   # peak, clipped, LUFS, side/mid, noise floor
  quality predictor    : ... $V -I $S dnsmos INV.tsv OUT.jsonl   # DNSMOS P.835 SIG/BAK/OVRL + P.808 (mean and min over 9 s windows)
                         ... $V -I $S nisqa  INV.tsv OUT.jsonl   # NISQA v2 MOS, noisiness, discontinuity, coloration, loudness
  speaker similarity   : ... $V -I $S spk    INV.tsv OUT.jsonl   # ECAPA cosine of VAD-cut speech to the voice reference + anchors
  lip sync             : ... $V -I $S sync   INV.tsv OUT.jsonl   # SyncNet LSE-D / LSE-C (every row of INV with a video)
INV.tsv columns: label, group, audio (npy [2,N]/[N,2] 32 kHz float, or a clip/wav), video (mp4 or -), voice_ref (wav or -).
Models run on the channel mean at 16 kHz (DNSMOS, ECAPA, VAD, SyncNet via ffmpeg), NISQA on the channel mean at 32 kHz (it resamples to
48 kHz itself).  Loudness and noise floor follow t2037/metrics2037.py (32 kHz, 50 ms frames, 10th percentile).  Rows are appended per label;
a rerun skips labels already in OUT.jsonl.  One process at a time, 8 threads at most."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1980")
from export1980 import RATE, band, load, lufs, write_wav  # noqa: E402

D = Path("/home/smarton/fasth3/data/t2077")
DL = D / "dl"
THREADS = 8


def db(x):
    return float(10 * np.log10(x + 1e-20))


def get_audio(p):
    """[2, N] float at 32 kHz: raw npy as is, otherwise one ffmpeg decode (AAC in the master mp4s is already 32 kHz stereo)."""
    p = str(p)
    if p.endswith(".npy"):
        a = load(p)
        return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"], capture_output=True)
    return np.frombuffer(r.stdout, "<f4").reshape(-1, 2).T.astype(np.float64)


def mono16(a):
    from scipy.signal import resample_poly

    return resample_poly(a.mean(0), 1, 2).astype(np.float32)  # 32 kHz -> 16 kHz


def read_inv(p):
    rows = []
    for l in Path(p).read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            f = l.split("\t")
            rows.append(dict(label=f[0], group=f[1], audio=f[2], video=f[3], ref=f[4]))
    return rows


def done_labels(out):
    return {json.loads(l)["label"] for l in Path(out).read_text().splitlines() if l.strip()} if Path(out).exists() else set()


def emit(out, row):
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------- loudness / noise floor ----------------
def side_mid(a, lo=None, hi=None):
    m, s = (a[0] + a[1]) / 2, (a[0] - a[1]) / 2
    if lo is not None:
        m, s = band(m, lo, hi), band(s, lo, hi)
    return round(db((s**2).sum()) - db((m**2).sum()), 2)


_vad = None


def vad_segments(x16):
    """Silero VAD (pip silero-vad 6.3, bundled model), speech segments in samples at 16 kHz."""
    global _vad
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    if _vad is None:
        _vad = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x16), _vad, sampling_rate=16000)
    return [(t["start"], t["end"]) for t in ts]


def cut(x16, segs):
    return np.concatenate([x16[s:e] for s, e in segs]) if segs else np.zeros(0, np.float32)


def do_loud(r):
    a = get_audio(r["audio"])
    fs = 32767 / 32768
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "x.wav"
        write_wav(w, a)
        lu = lufs(w)
    f = int(0.05 * RATE)
    n = a.shape[1] // f
    fr = 10 * np.log10((a[:, : n * f].mean(0).reshape(n, f) ** 2).mean(1) + 1e-20)
    x16 = mono16(a)
    segs = vad_segments(x16)
    speech = np.zeros(len(x16), bool)
    for s, e in segs:
        speech[s:e] = True
    q = x16[~speech]  # VAD non-speech samples
    nf_vad = round(db(float((q.astype(np.float64) ** 2).mean())), 1) if len(q) >= 8000 else None
    return {
        "sec": round(a.shape[1] / RATE, 2),
        "peak_raw": round(float(np.abs(a).max()), 4),
        "peak_dbfs": round(db(np.abs(a).max() ** 2), 2),
        "over_1.0": int((np.abs(a) > 1.0).sum()),
        "at_or_over_full_scale": int((np.abs(a) >= fs).sum()),
        "lufs": lu,
        "side_mid_db": side_mid(a),
        "noise_floor_dbfs": round(float(np.percentile(fr, 10)), 1),
        "noise_floor_vad_dbfs": nf_vad,
        "vad_speech_s": round(sum(e - s for s, e in segs) / 16000, 2),
        "vad_quiet_s": round(len(q) / 16000, 2),
    }


# ---------------- DNSMOS ----------------
def make_dnsmos():
    import librosa
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    sig = ort.InferenceSession(str(DL / "dnsmos/sig_bak_ovr.onnx"), sess_options=so)
    p808 = ort.InferenceSession(str(DL / "dnsmos/model_v8.onnx"), sess_options=so)
    P = {
        "ovr": np.poly1d([-0.06766283, 1.11546468, 0.04602535]),
        "sig": np.poly1d([-0.08397278, 1.22083953, 0.0052439]),
        "bak": np.poly1d([-0.13166888, 1.60915514, -0.39604546]),
    }  # non-personalised fit of dnsmos_local.py

    def mel(x):
        m = librosa.feature.melspectrogram(y=x, sr=16000, n_fft=321, hop_length=160, n_mels=120)
        return ((librosa.power_to_db(m, ref=np.max) + 40) / 40).T

    def run(r):
        x = mono16(get_audio(r["audio"]))
        n = int(9.01 * 16000)
        while len(x) < n:
            x = np.append(x, x)
        hops = int(np.floor(len(x) / 16000) - 9.01) + 1
        out = {k: [] for k in ("sig", "bak", "ovr", "p808")}
        for i in range(hops):
            seg = x[int(i * 16000) : int((i + 9.01) * 16000)]
            if len(seg) < n:
                continue
            s, b, o = sig.run(None, {"input_1": seg[None, :].astype("float32")})[0][0]
            m = p808.run(None, {"input_1": mel(seg[:-160]).astype("float32")[None]})[0][0][0]
            out["sig"].append(P["sig"](s))
            out["bak"].append(P["bak"](b))
            out["ovr"].append(P["ovr"](o))
            out["p808"].append(float(m))
        row = {"windows": len(out["sig"])}
        for k, v in out.items():
            row[f"dnsmos_{k}"] = round(float(np.mean(v)), 3)
            row[f"dnsmos_{k}_min"] = round(float(np.min(v)), 3)
        return row

    return run


# ---------------- NISQA (runs as its own call so the downloaded package is loaded by path) ----------------
def do_nisqa(inv, out):
    todo = [r for r in inv if r["label"] not in done_labels(out)]
    if not todo:
        return
    import soundfile as sf

    wd = D / "wav-nisqa"
    wd.mkdir(exist_ok=True)
    for r in todo:
        a = get_audio(r["audio"])
        sf.write(str(wd / f"{r['label']}.wav"), a.mean(0).astype(np.float32), RATE, subtype="FLOAT")
    sys.path.insert(0, str(D / "code-nisqa/NISQA-master"))
    import torch

    torch.set_num_threads(THREADS)
    from nisqa.NISQA_model import nisqaModel

    od = D / "nisqa-out"
    od.mkdir(exist_ok=True)
    args = dict(mode="predict_dir", pretrained_model=str(DL / "nisqa-weights/nisqa.tar"), data_dir=str(wd), output_dir=str(od),
                num_workers=0, bs=1, tr_bs_val=1, tr_num_workers=0, ms_channel=None, deg=None, csv_file=None, csv_deg=None)
    nisqaModel(args).predict()
    import csv

    for row in csv.DictReader(open(od / "NISQA_results.csv")):
        lab = Path(row["deg"]).stem
        if lab in done_labels(out) or lab not in {r["label"] for r in todo}:
            continue
        emit(out, {"label": lab, **{f"nisqa_{k}": round(float(row[c]), 3) for k, c in
                                    (("mos", "mos_pred"), ("noisiness", "noi_pred"), ("discontinuity", "dis_pred"),
                                     ("coloration", "col_pred"), ("loudness", "loud_pred"))}})


# ---------------- speaker similarity ----------------
def make_spk():
    import torch

    torch.set_num_threads(THREADS)
    from speechbrain.inference.speaker import EncoderClassifier

    enc = EncoderClassifier.from_hparams(source=str(DL / "ecapa"), savedir=str(D / "ecapa-run"), run_opts={"device": "cpu"})

    def emb(x16):
        with torch.no_grad():
            e = enc.encode_batch(torch.from_numpy(x16)[None]).squeeze()
        return (e / e.norm()).numpy()

    def wav16(path):
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True)
        return np.frombuffer(r.stdout, "<f4").copy()

    def speech_of(x16):
        return cut(x16, vad_segments(x16))

    def ref_info(refpath):
        s = speech_of(wav16(refpath))
        h = len(s) // 2
        return {"ref": emb(s), "ref_s": round(len(s) / 16000, 2), "half_cos": round(float(emb(s[:h]) @ emb(s[h:])), 3)}

    refs = {}

    def run(r):
        if r["ref"] == "-":
            return None
        if r["ref"] not in refs:
            refs[r["ref"]] = ref_info(r["ref"])
        ri = refs[r["ref"]]
        s = speech_of(mono16(get_audio(r["audio"])))
        row = {"ref_file": r["ref"], "clip_speech_s": round(len(s) / 16000, 2), "ref_speech_s": ri["ref_s"], "ref_half_vs_half_cos": ri["half_cos"]}
        if len(s) >= 16000:  # one second of speech at least
            row["spk_cos"] = round(float(emb(s) @ ri["ref"]), 3)
            h = len(s) // 2
            row["spk_cos_halves"] = [round(float(emb(s[:h]) @ ri["ref"]), 3), round(float(emb(s[h:]) @ ri["ref"]), 3)]
            x16 = mono16(get_audio(r["audio"]))  # per VAD stretch of 1 s or more: [start s, length s, cosine], for clips with two speakers
            row["spk_cos_segments"] = [[round(st / 16000, 2), round((en - st) / 16000, 2), round(float(emb(x16[st:en]) @ ri["ref"]), 3)]
                                       for st, en in vad_segments(x16) if en - st >= 16000]
        else:
            row["spk_cos"] = None
        return row

    def anchors(refpath):
        ri = ref_info(refpath)
        out = {"ref_half_vs_half_cos": ri["half_cos"], "ref_speech_s": ri["ref_s"], "other_speakers": {}}
        for f in sorted((DL / "anchor-speakers").iterdir()):
            out["other_speakers"][f.name] = round(float(emb(speech_of(wav16(f))) @ ri["ref"]), 3)
        return out

    return run, anchors


# ---------------- main ----------------
def main():
    mode, inv_p, out = sys.argv[1], sys.argv[2], sys.argv[3]
    inv = read_inv(inv_p)
    if mode == "nisqa":
        return do_nisqa(inv, out)
    done = done_labels(out)
    if mode == "loud":
        fn = do_loud
    elif mode == "dnsmos":
        fn = make_dnsmos()
    elif mode == "sync":
        sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t2077")
        import soundfile as sf
        from sync2077 import sync_clip

        def fn(r):
            if r["video"] == "-":
                return None
            a = get_audio(r["audio"])
            w = D / "sync-work" / f"{r['label']}.wav"
            w.parent.mkdir(exist_ok=True)
            write_wav(w, a)
            return sync_clip(r["label"], r["video"], w, THREADS)
    elif mode == "spk":
        fn, anchors = make_spk()
        refs = sorted({r["ref"] for r in inv if r["ref"] != "-"})
        for rf in refs:
            if f"ANCHORS:{rf}" not in done:
                emit(out, {"label": f"ANCHORS:{rf}", **anchors(rf)})
    else:
        raise SystemExit("unknown mode " + mode)
    for r in inv:
        if r["label"] in done:
            continue
        res = fn(r)
        if res is not None:
            emit(out, {"label": r["label"], "group": r["group"], **res})
            print(r["label"], json.dumps(res)[:200], flush=True)


if __name__ == "__main__":
    main()
