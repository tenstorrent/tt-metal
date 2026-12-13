"""Task 1744: make drive1744.py from task 1735's driver (drive1735e.py, not edited). Each replacement must occur exactly N times."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
REC_OLD = '"keep_audio_encoder": bool(getattr(pipeline, "keep_audio_encoder", None)),'
REC_NEW = (
    '"keep_audio_encoder": _plain(getattr(pipeline, "keep_audio_encoder", None)), "keep_arm": KEEP, '
    '"audio_encoder_kept": _plain(getattr(pipeline, "_audio_encoder_kept", None)),'
)
EDITS = [
    # the arm: the tree's default (kept beside a kept VAE), or off, or on as serving passes it; on the class before the build
    (
        "        CLS.keep_audio_encoder = True\n",
        '        if KEEP != "default":  # task 1744: arm A is the tree\'s default, arm B is off\n'
        '            CLS.keep_audio_encoder = KEEP == "on"\n',
        1,
    ),
    ("        pipeline.keep_audio_encoder = True  # task 1735: as serving loads it, a new soundtrack finds its encoder\n", "", 1),
    (REC_OLD, REC_NEW, 2),
    # task 1735's extra decode of the kept rows is not part of serving: only on request
    (
        '    if arm in ("va", "vb") and w.size:\n        _round_trip(',
        '    if os.environ.get("T1744_RT") == "1" and arm in ("va", "vb") and w.size:\n        _round_trip(',
        1,
    ),
    (
        "AUDIO_HOP = 800 ",
        'KEEP = os.environ.get("T1744_KEEP", "default")  # task 1744: default | off | on\n'
        'assert KEEP in ("default", "off", "on"), KEEP\n'
        "AUDIO_HOP = 800 ",
        1,
    ),
]
for old, new, n in EDITS:
    assert src.count(old) == n, (old[:60], src.count(old), n)
    src = src.replace(old, new)
Path(sys.argv[2]).write_text(src)
print("ok", len(src))
