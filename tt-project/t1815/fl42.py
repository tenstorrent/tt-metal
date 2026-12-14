import sys, numpy as np, av
def gray(path):
    out = []
    with av.open(path) as c:
        vs = c.streams.video[0]; vs.thread_type = "AUTO"
        for f in c.decode(vs):
            out.append(f.reformat(format="gray").to_ndarray())
    return np.stack(out).astype(np.float32)
for tag, p in zip(sys.argv[1::2], sys.argv[2::2]):
    y = gray(p); h, w = y.shape[1:]; sx, sy = w / 1344.0, h / 768.0
    for name, (x0, y0, S) in (("sign", (1150, 300, 192)), ("leaves", (0, 270, 192))):
        a, q, n = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[:, q:q + n, a:a + n]
        d = win[1:] - win[:-1]; d = d - d.mean((1, 2), keepdims=True)
        per = np.abs(d).mean((1, 2))
        bl = [round(float(per[i:i + 24].mean()), 2) for i in range(0, len(per), 24)]
        dr = [round(float(np.abs(win[i] - win[24]).mean()), 1) for i in (48, 96, 144, 192, 240)]
        print("FL42", tag, name, "flicker per 24-frame block", bl, "| mean |frame - frame 24| at 48 96 144 192 240", dr, "| frames 24.. mean", round(float(per[24:].mean()), 4))
