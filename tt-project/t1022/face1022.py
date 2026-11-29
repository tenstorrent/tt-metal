"""t1022: the small-face count of piece 2 (coordinator update 14:30 PST 11-29): crops of the face of one seed, enlarged,
for dense, arm T (first 2 low-res, both full-res forwards dense) and arm S (the same with Sol on forward 4), one row an
arm, to count face defects on crops rather than on whole-frame sheets. CPU only.
  python -I face1022.py <out folder> <seed> <width> <height> <scale> <frame,frame,...> <dense cx,cy> <T and S cx,cy>"""
import sys, cv2, numpy as np
out, s = sys.argv[1:3]
w, h = int(sys.argv[3]), int(sys.argv[4]); sc = float(sys.argv[5]); frames = [int(v) for v in sys.argv[6].split(",")]
dc, ac = (tuple(int(v) for v in a.split(",")) for a in sys.argv[7:9])
rows = []
for lab, path, c in (("dense", f"/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s{s}.mp4", dc),
                     ("T", f"/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s{s}.mp4", ac),
                     ("S", f"/home/smarton/fasth3/data/t1022/out/4dd5215c522c-first2/S_s{s}.mp4", ac)):
    cap, row = cv2.VideoCapture(path), []
    for t in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, f = cap.read()
        k = cv2.resize(cv2.getRectSubPix(f, (w, h), c), None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        cv2.putText(k, f"{lab} f{t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        row.append(k)
    rows.append(np.hstack(row))
cv2.imwrite(f"{out}/s{s}.faces.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("wrote", f"{out}/s{s}.faces.jpg")
