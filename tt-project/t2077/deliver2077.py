"""Task 2077: build the delivery texts from the merged table (no verdict: measures and how to read them only).
Usage: python -I deliver2077.py   (reads summary.json, table.json, SHA256SUMS of /home/smarton/fasth3/private/t2077-sound-scores;
writes message.txt, rows-note.txt, mac-note.txt to /home/smarton/fasth3/data/t2077/out and prints their lengths)."""
import json
import re
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
import msg2077 as M  # noqa: E402

O = M.O
L = "http://127.0.0.1:18701/#task="
HEAD = "CPU sound measures; no verdict of FastH3; calibration rows = served 8+3 and TT Console"


def link(n):
    return f"[task #{n}]({L}{n})"


def sha(name):
    for line in (O / "SHA256SUMS").read_text().splitlines():
        h, f = line.split()
        if f == name:
            return h
    raise SystemExit(f"no sha256 of {name}")


def strip(lines):
    out = []
    for s in lines:
        s = s.replace(" (t2058)", "").replace(" (t2062 job 1)", "").replace(", vo (n=3)", " (n=3)").replace(", streamer first+last", ", streamer")
        s = s.replace("EXTRA Flash dense first+last + voice (job 432 control), hedgehog packet (n=1)", "Extra: Flash dense + voice, hedgehog (job 432 control)")
        s = s.replace("EXTRA Flash C2S coarse-only first+last + voice (job 432 coarse), hedgehog packet (n=1)",
                      "Extra: Flash C2S coarse-only + voice, hedgehog (job 432 coarse)")
        s = s.replace("EXTRA Flash dense first+last + voice (job 432 control), s42", "Extra: Flash dense + voice, hedgehog (job 432 control), s42")
        s = s.replace("EXTRA Flash C2S coarse-only first+last + voice (job 432 coarse), s42", "Extra: Flash C2S coarse-only + voice, hedgehog (job 432 coarse), s42")
        out.append(s)
    return out


def tiny(lines):
    """Shorter lines for the 4,000-character note: no ranges on the two predictors."""
    out = []
    for s in strip(lines):
        name, vals = s.split(": ", 1)
        v = vals.split(" | ")
        v[2] = v[2].split(" ")[0]
        v[3] = v[3].split(" ")[0]
        name = name.replace("ErosMax web, served 8+3", "ErosMax web 8+3").replace("ErosMax 8+3 LCM as served, streamer", f"ErosMax 8+3 served, streamer ({link(2062)})")
        name = name.replace("Flash 6 fwd ", "Flash ").replace("Sol sparse tau 1.25", "Sol sparse").replace("first+last + voice", "+ voice")
        name = name.replace("picture references, no voice", "picture refs, no voice").replace(" (n=5)", "").replace(" (n=3)", "")
        out.append(f"{name}: {' | '.join(v)}")
    return out


COLS = "LUFS | floor dBFS | DNSMOS OVRL | NISQA MOS | speaker cosine | SyncNet LSE-D / LSE-C"
ROWCOLS = "LUFS | floor dBFS | DNSMOS SIG BAK OVRL | NISQA MOS | speaker cosine | LSE-D / LSE-C"
PEAK = " | 0.0 dBFS, 1 at full scale, 0 over"


def clip_rows():
    """The 14 Flash clips; the peak text is the same on all of them and is said once in the text."""
    rows = strip(M.flash_rows())
    assert len(rows) == 14 and all(PEAK in r for r in rows), rows
    return [r.replace(PEAK, "").replace("Flash 6 fwd ", "") for r in rows]

READ = f"""How to read them (the baseline is the calibration rows; compare inside one scene only):
- DNSMOS P.835 and NISQA v2, 1 to 5, higher = a higher predicted listener rating. Their authors validated them on human ratings of real speech of one talker (DNSMOS: noisy and noise-suppressed speech of the DNS Challenge at 16 kHz, nothing above 8 kHz; NISQA: phone and VoIP speech with codec, packet loss and noise). Neither was validated on generated speech, cartoon voices, music or effects. The coffee clips have no speech, so their 0.8 to 1.8 says "no speech". The scene moves both scores more than the model does: NISQA reads the momo and streamer scenes at 1.5 to 3.7 on every model, Console included, and hedgehog and mallow at 2.6 to 4.6. On the 72 clips with 3 s of speech or more the two agree only loosely (r = 0.52).
- Spectrograms of the lowest and highest clip were read: the lowest DNSMOS OVRL among speech clips is Console momo s42 (2.21), which shows clean harmonics, dark pauses and no visible hiss; the highest is ErosMax web mallow s43 (3.42), which shows a haze in its 2.3 to 3.0 s pause. DNSMOS's order does not simply follow the visible noise floor; NISQA's top (ErosMax fast mallow s42, 4.59) does have the darker pauses.
- Speaker cosine: ECAPA (speechbrain/spkrec-ecapa-voxceleb, trained on VoxCeleb interviews of humans; same-speaker threshold there near 0.25) on the speech Silero VAD keeps, against the voice file the clip was given. Anchors on this voice file: its first half against its second half 0.765; three other speakers 0.108 to 0.186; clips that were not given the voice -0.17 to 0.17 (those values are in brackets). The two extra hedgehog clips read 0.015 and 0.047, each speech stretch alone 0.02 to 0.06: their scene has two cartoon speakers and the reference is a man's voice, and cartoon or pitched voices are outside the model's training data.
- SyncNet (joonson/syncnet_python, syncnet_v2.model, trained on video of humans facing the camera): LSE-D lower = closer, LSE-C higher = closer. Detector S3FD at scale 0.25, faces of 100 px or more, tracks of 100 frames or more at 25 fps, crop 224x224 at crop scale 0.40; the crops were looked at. Tracked: the man of the 12 Flash clips (one track of 254 frames each) and the woman of the momo and streamer scenes on every model. No track, nothing forced: hedgehog (3D cartoon animals; both extra clips), mallow (2D anime), Console coffee (face under 100 px). A tracked face with no speech (ErosMax web coffee) reads LSE-C 0.05 to 0.18.
- Loudness: FFmpeg ebur128 (BS.1770 gating) on the 32 kHz stereo sound, raw float where the clip has it, else the mp4's AAC track. The two extra clips read -9.2 and -9.0 LUFS raw, -9.3 and -9.1 on the mp4, and Console hedgehog s42 -17.1, against the owner's agent's FFmpeg R128 read of -9.2, -9.1 and -17.0. All 14 Flash clips have a peak of exactly 0.0 dBFS with one sample at full scale and none over. Six Console clips have 1 or 2 samples at or over full scale after the AAC decode (peak up to +0.06 dBFS). No other clip has any. Floor = 10th percentile of the 50 ms frame levels; in scenes with room sound it is that room sound. The level of the stretches the VAD calls non-speech (flrq in the files) holds unmarked voice and other sound on momo, streamer and coffee, so it is no hiss floor there."""


def files_line():
    return (f"Files on blx04, /home/smarton/fasth3/private/t2077-sound-scores/: table.txt (per clip, sha256 {sha('table.txt')}), "
            f"table.csv ({sha('table.csv')}), table.json ({sha('table.json')}: every column, what each measure is, what it was validated on, "
            f"its limits, the looks, tool versions, model sha256, commands), summary.json ({sha('summary.json')}), SHA256SUMS.")


def tools_line(t):
    v = t["tools"]
    return (f"Tools: DNSMOS P.835 (sig_bak_ovr.onnx and model_v8.onnx, onnxruntime {v['onnxruntime']}), NISQA v2 (nisqa.tar, torch {v['torch']}), "
            f"ECAPA (speechbrain {v['speechbrain']}) on Silero VAD {v['silero-vad']} speech, SyncNet (syncnet_python, syncnet_v2.model, S3FD sfd_face.pth), "
            f"FFmpeg {t['ffmpeg'].split(' ')[0]} ebur128, librosa {v['librosa']}, numpy {v['numpy']}. Public files only, no token, CPU only.")


def main():
    t = json.loads((O / "table.json").read_text())
    n = len(t["rows"])
    cal, rest, flash, rows = (strip(M.summary_lines(k)) for k in ("cal", "rest", "flash")), None, None, clip_rows()
    cal, rest, flash = list(cal)
    out = Path("/home/smarton/fasth3/data/t2077/out")
    out.mkdir(exist_ok=True)

    msg = [f"The sound table is done: {n} existing clips scored on blx04's CPUs (no device, no render) with DNSMOS P.835, NISQA v2, ECAPA speaker "
           f"cosine, SyncNet and FFmpeg R128 loudness; it has gone to ltx-rt-mac for its read (note @MACNOTE@).", "", HEAD, "",
           f"Mean over seeds [min..max]: {COLS}. A speaker cosine in brackets is to a voice the clip was not given; \"-\" = not computed.", "",
           f"Calibration rows (master cases of 12-17, seeds 42-46; the streamer line is the served recipe of {link(2062)}, seeds 42-44):"] + cal + [
           "", f"Flash, 6 forwards, a man says one line, 10 s (clips of {link(2058)}, seeds 42-44), and the two extra clips of blx04 job 432:"] + flash + [
           "", f"The Flash clips one by one (each peaks at exactly 0.0 dBFS with one sample at full scale and none over): {ROWCOLS}"] + rows + [
           "", f"Other arms on the same scenes (master cases; {link(2062)} arms on the streamer scene). Lip sync was run on their clips of the scenes with a human speaker (momo, streamer); \"not run\" = hedgehog, mallow or coffee:"] + rest + [
           "", READ, "", files_line(), tools_line(t), f"Scripts: tt-project/t2077/score2077.py (one usage line per measure) and table2077.py, from FastH3 {link(2077)}."]
    (out / "message.txt").write_text("\n".join(msg) + "\n")

    hashes = t["model_files_sha256"]
    keep = ("dnsmos/sig_bak_ovr.onnx", "dnsmos/model_v8.onnx", "nisqa-weights/nisqa.tar", "ecapa/embedding_model.ckpt", "syncnet-weights/syncnet_v2.model",
            "syncnet-weights/sfd_face.pth", "pip silero-vad/silero_vad.jit")
    note = [f"ROWS: {HEAD}", f"{n} clips, FastH3 {link(2077)}. Mean over seeds [min..max]: {COLS}. Cosine in brackets = voice not given.",
            "Calibration rows:"] + cal + ["Flash and extra rows:"] + flash + ["Flash clips one by one (each: peak 0.0 dBFS, 1 sample at full scale, 0 over): " + ROWCOLS] + rows + ["Other arms:"] + rest + [
            "Speaker anchors: reference half against half 0.765; other speakers 0.108 to 0.186; clips not given the voice -0.17 to 0.17.",
            files_line(), tools_line(t), "Model sha256: " + "; ".join(f"{k} {hashes[k]}" for k in keep) + " (all in table.json).",
            "Commands: " + "; ".join(t["commands"]) + " (venv /home/smarton/fasth3/data/t2077/venv, python -I, one process, nice 19, cores 16-31,48-63)."]
    (out / "rows-note.txt").write_text("\n".join(note) + "\n")

    mac = [f"Request: please take this table for your read of the sound of the Flash voice clips when you are back; no answer is needed. The owner's "
           f"agent ordered it (message id 7203): \"Post the table here and pass it to ltx-rt-mac for its read. No verdict needed from you.\"", "", HEAD, "",
           f"On blx04: /home/smarton/fasth3/private/t2077-sound-scores/table.txt (sha256 {sha('table.txt')}), table.csv, and table.json "
           f"(sha256 {sha('table.json')}: all columns, per measure what it is, what it was validated on and its limits, looks, tool versions, model "
           f"sha256, commands). {n} clips, from FastH3 {link(2077)}.",
           "Tools: DNSMOS P.835, NISQA v2, ECAPA (speechbrain) on Silero VAD speech, SyncNet with S3FD, FFmpeg ebur128; public files, CPU only.", "",
           f"Mean over seeds: {COLS} [min..max]; cosine in brackets = voice not given.", "Calibration rows:"] + tiny(M.summary_lines("cal")) + [
           f"Flash, a man says one line (clips of {link(2058)}), and the extra clips of job 432:"] + tiny(M.summary_lines("flash")) + ["",
           "How to read them: compare inside one scene only; the scene moves DNSMOS and NISQA more than the model does, and both were validated on "
           "real human speech, not on generated or cartoon voices (coffee has no speech: its rows say that). Speaker anchors: the voice file's halves "
           "0.765, other speakers 0.108 to 0.186, clips not given the voice -0.17 to 0.17; the extra hedgehog clips have two cartoon speakers. "
           "SyncNet tracks only the human faces (the Flash man, the momo and streamer woman); no track on hedgehog and mallow, nothing forced; a "
           "tracked face with no speech reads LSE-C 0.05 to 0.18. All 14 Flash clips peak at exactly 0.0 dBFS with one sample at full scale.",
           "[Authored by AI]"]
    (out / "mac-note.txt").write_text("\n".join(mac) + "\n")
    for f in ("message.txt", "rows-note.txt", "mac-note.txt"):
        print(f, len((out / f).read_text()))
    bad = re.findall(r"\b(good|bad|passed|failed|pass|fail|better|worse)\b", "\n".join(msg + note + mac))
    print("verdict words:", bad)


if __name__ == "__main__":
    main()
