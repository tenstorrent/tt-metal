"""t1022: one row of crops of a clip at given frames, enlarged, to check a rater's remark at full size. CPU only.
  python -I crop1022.py <clip.mp4> <out.jpg> <label> <centre x> <centre y> <width> <height> <scale> <frame,frame,...>"""
import sys, cv2, numpy as np
clip, out, lab = sys.argv[1:4]
cx, cy, w, h = (int(v) for v in sys.argv[4:8]); sc = float(sys.argv[8])
cap, row = cv2.VideoCapture(clip), []
for t in (int(v) for v in sys.argv[9].split(",")):
    cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, f = cap.read()
    c = cv2.resize(cv2.getRectSubPix(f, (w, h), (cx, cy)), None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    cv2.putText(c, f"{lab} f{t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    row.append(c)
cv2.imwrite(out, np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 92])
