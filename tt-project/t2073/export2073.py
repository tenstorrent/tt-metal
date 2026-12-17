"""Task 2073, files only: a clip's sound through the existing audio export step (task 1989's `export_step` in the
private clone of the serving project's code: side cut in the voice band, and mono), as raw listening copies.
No lift, no limiter, no render: the step alone on the wav's samples. Usage: export2073.py <in.wav> <out dir> <stem>"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

STEP_FILE = "/home/smarton/fasth3/data/t1989/ltx-server/ltx_server/audio_limit.py"  # commit 2c6224db3f41


def main():
    src, out, stem = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    spec = importlib.util.spec_from_file_location("audio_limit_t1989", STEP_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x, rate = sf.read(str(src), dtype="float32", always_2d=True)  # (samples, channels)
    info = sf.info(str(src))
    a = np.ascontiguousarray(x.T)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for step in ("side_cut", "mono"):
        b = mod.export_step(a, rate, step)
        assert b.shape == a.shape, (b.shape, a.shape)
        path = out / f"{stem}-export-{step}.wav"
        sf.write(str(path), b.T, rate, subtype=info.subtype)
        rows.append(
            {
                "step": step,
                "file": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source": str(src),
                "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                "peak_before": round(float(np.abs(a).max()), 4),
                "peak_after": round(float(np.abs(b).max()), 4),
                "mid_changed_max": round(float(np.abs((b[0] + b[1]) - (a[0] + a[1])).max() / 2), 7),
                "rate": rate,
                "subtype": info.subtype,
            }
        )
        print("T2073 EXPORT " + json.dumps(rows[-1]))
    (out / f"{stem}-export-rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
