"""t1022: the blind crop sheets' own crops (640x448 at 0.6 of the width, frames at 0.15, 0.6 and 0.9 of the clip) of one
seed for dense, arm T (first 2 low-res, both full-res forwards dense) and arm S (the same with Sol on forward 4), side
by side with their names, to check what a rater named in S against T. CPU only.
  python -I tri1022.py <dense folder> <T folder> <S folder> <out folder> <seed,seed,...>"""
import sys, cv2, numpy as np
D, T, S, out = sys.argv[1:5]
for s in sys.argv[5].split(","):
    cols = []
    for lab, path in (("dense", f"{D}/dense_s{s}.mp4"), ("T", f"{T}/T_s{s}.mp4"), ("S", f"{S}/S_s{s}.mp4")):
        cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); r = []
        for fr in (0.15, 0.6, 0.9):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * fr)); ok, f = cap.read(); h, w = f.shape[:2]
            c = f[(h - 448) // 2:(h + 448) // 2, int(w * 0.6) - 320:int(w * 0.6) + 320].copy()
            cv2.putText(c, f"{lab} s{s} f{int(n * fr)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            r.append(c)
        cols.append(np.vstack(r))
    cv2.imwrite(f"{out}/s{s}.tri.jpg", np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", f"{out}/s{s}.tri.jpg")
