"""Task 1985: the wavs. python pairs1985.py <arms dir> <out dir> <clip>:<full-h3 label or none>...
Plain files as the step would hand them to the encode (16-bit, no gain): <clip>__raw.wav, __sidecut.wav, __mono.wav.
Pairs, a then b with 0.7 s of silence between, both at one loudness (BS.1770 on the stereo file: the quieter one's level, lower
if a peak would pass -1 dBFS): <clip>__a-raw__then__b-sidecut.wav, __a-raw__then__b-mono.wav, __a-sidecut__then__b-<full h3>.wav.
INDEX.txt lists each file with one line."""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
from meas1985 import lufs_stereo

FS = 32000
NAME = {"raw": "the raw clip (vocoder output, nothing done)", "sidecut": "arm A: side signal cut in 150 Hz-5 kHz, stereo kept outside it",
        "mono": "arm B: plain mono, (L+R)/2 on both channels"}


def w16(p, x):
    assert np.abs(x).max() <= 1.0, (p, np.abs(x).max())
    sf.write(str(p), x.T, FS, subtype="PCM_16")


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); idx = []
    ld = lambda n: np.load(d / n, allow_pickle=False).astype(np.float64)
    for a in sys.argv[3:]:
        clip, ref = a.split(":"); X = {k: ld(f"{clip}--{k}.npy") for k in NAME}
        for k, x in X.items():
            w16(out / f"{clip}__{k}.wav", x)
            idx.append(f"{clip}__{k}.wav | {clip}, {NAME[k]}; as the step hands it to the encode, no gain; {lufs_stereo(x):.1f} LUFS, peak {20 * np.log10(np.abs(x).max()):.1f} dBFS")
        pairs = [("raw", X["raw"], "sidecut", X["sidecut"]), ("raw", X["raw"], "mono", X["mono"])]
        if ref != "none":
            pairs.append(("sidecut", X["sidecut"], ref, ld(f"{ref}--raw.npy")))
        for na, xa, nb, xb in pairs:
            la, lb = lufs_stereo(xa), lufs_stereo(xb); pk = lambda x: 20 * np.log10(np.abs(x).max())
            t = min(la, lb, la - pk(xa) - 1.0, lb - pk(xb) - 1.0); ga, gb = t - la, t - lb
            ya, yb = xa * 10 ** (ga / 20), xb * 10 ** (gb / 20)
            f = f"{clip}__a-{na}__then__b-{nb}.wav"
            w16(out / f, np.concatenate([ya, np.zeros((2, int(0.7 * FS))), yb], axis=1))
            what = lambda n: NAME.get(n, f"full H3 at quality high, the same seed ({n}), raw")
            idx.append(f"{f} | first a = {what(na)}; 0.7 s of silence; then b = {what(nb)}; both at {t:.1f} LUFS (gain a {ga:+.2f} dB, b {gb:+.2f} dB)")
    (out / "INDEX.txt").write_text("Task 1985, audio candidate fix as files only (nothing of this is in the tree or at serving). 32 kHz stereo, 16-bit.\n"
                                   "Clips: ErosMax fast as served (seeds 44, 42; 43 as an extra with no full H3 twin), old 10Eros (seed 44, its only seed).\n"
                                   "Rows and the method: /home/smarton/fasth3/tt-metal/tt-project/t1985/NOTES.md\n\n" + "\n".join(idx) + "\n")
    print("\n".join(idx))


if __name__ == "__main__":
    main()
