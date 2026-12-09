# task 1536: the rule's two windows (text 1150,300,192; leaves 0,270,192) at frames 24, 48, 72, 88, 106 of each clip, 2x, with a
# fixed cross at the window's centre, and under each row the difference to the clip's own frame 24 (x4): a look, no number.
import sys, cv2, numpy as np
out = sys.argv[1]
clips = [a.split("=", 1) for a in sys.argv[2:]]
FR = [24, 48, 72, 88, 106]
for name, (x, y, s) in (("text", (1150, 300, 192)), ("leaves", (0, 270, 192))):
    rows = []
    for label, path in clips:
        cap = cv2.VideoCapture(path)
        fr = {}
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i in FR:
                fr[i] = f[y:y + s, x:x + s].copy()
            i += 1
        top, bot = [], []
        for k in FR:
            c = cv2.resize(fr[k], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.line(c, (s, 0), (s, 2 * s), (0, 255, 255), 1); cv2.line(c, (0, s), (2 * s, s), (0, 255, 255), 1)
            cv2.putText(c, f"{label} f{k}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            d = cv2.resize(np.clip(cv2.absdiff(fr[k], fr[24]).astype(np.int32) * 4, 0, 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.putText(d, f"|f{k} - f24| x4", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            top.append(c); bot.append(d)
        rows += [np.hstack(top), np.hstack(bot)]
    cv2.imwrite(f"{out}/windows-{name}.png", np.vstack(rows))
    small = cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{out}/windows-{name}-small.jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("done")
