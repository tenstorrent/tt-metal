"""Task 1303: the encoder check of enc_check.py with single x264 options switched off at the veryfast
preset, to name the option that stills the last two frames. Same usage as enc_check.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc_check  # noqa: E402

V = ["-preset", "veryfast", "-crf", "23", "-x264-params"]
enc_check.SETTINGS = {
    "veryfast-crf23-mbtree0": V + ["mbtree=0"],
    "veryfast-crf23-bframes0": V + ["bframes=0"],
    "veryfast-crf23-bframes0-mbtree0": V + ["bframes=0:mbtree=0"],
    "veryfast-crf23-lookahead0": V + ["rc-lookahead=0"],
}
enc_check.main()
