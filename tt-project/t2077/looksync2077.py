"""Task 2077 look: one sheet of the SyncNet face crops (the middle frame of the longest track of each clip that has one), to see what S3FD
tracked.  Usage: python -I looksync2077.py OUT.png   (reads rows-sync.jsonl and sync-work/<label>/pycrop/c/*.avi; a private look file)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

O = Path("/home/smarton/fasth3/private/t2077-sound-scores")
W = Path("/home/smarton/fasth3/data/t2077/sync-work")
S = 128
tiles = []
for line in open(O / "rows-sync.jsonl"):
    r = json.loads(line)
    short = r["label"].replace("master-", "").replace("erosmax-", "e").replace("t2058-", "").replace("-vo-n243", "").replace("extra-t2069-", "x-")
    t = np.zeros((S + 14, S, 3), np.uint8)
    if r.get("face") == "track":
        i = int(np.argmax([a[0] for a in r["all_tracks"]]))
        cap = cv2.VideoCapture(str(W / r["label"] / "pycrop/c" / f"{i:05d}.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, fr = cap.read()
        if ok:
            t[:S] = cv2.resize(fr, (S, S))
    else:
        cv2.putText(t, "no track", (20, S // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(t, short[:21], (1, S + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    tiles.append(t)
n = 9
while len(tiles) % n:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[k:k + n]) for k in range(0, len(tiles), n)]))
print("tiles", len(tiles))
