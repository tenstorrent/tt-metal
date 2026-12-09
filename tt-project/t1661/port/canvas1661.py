"""canvas1661.py <c<width>x<height>> boxes | sheets | fit IN OUT | run TOOL [ARGS...]
Task 1661's copy of task 1633's canvas1633.py, with one switch, T1661_PLACE (environment):
  fractions (the default)  RULE-1661's crop sentence: "A crop or mask made for 1344x768 is scaled to this canvas by the
          same fractions of width and height". method.py and perframe.py scale their boxes that way themselves and run
          unchanged (method.py: a square window, its side by the width fraction); crisp.py, sway.py and the crop sheets
          get the scaled boxes. Every box is inside the canvas, so no line falls back. The boxes then hold what the
          canvas shows at those fractions, which is not the picture content of the 1344x768 boxes (boxes prints both).
  content  canvas1633.py's placement, unchanged: the text below.
CPU only: qual1661.sh's measures on the clips of a plan token with a canvas suffix (drive_flash1661.py: -c1536x672,
-c768x1344). The measure tools are written for 1344x768 frames and for boxes of the 1344x768 start picture; a canvas
clip was given that picture scaled to cover the canvas and centre-cropped (the driver's _cover). So:
  run     the tool as `python -I TOOL ARGS` would, with its 1344x768 literals replaced by the canvas, and its boxes by
          the same picture content in canvas px (the box scaled and shifted as the picture was). A box that is not
          whole inside the canvas is not measured there: line 1 (flicker) is then read on each clip's own still pixels
          (method.py's static_still), lines 4 and 5 (fur detail, thin lines) on the whole frame; the sway is read on
          the part of the sign crop that is inside the canvas. Every replacement must be found exactly as often as
          listed in edits(), else the tool is not run (a changed tool fails, it does not measure something else).
  boxes   the boxes as json: qual1661.sh keeps it as canvas.json and its table names the reading of each line
  sheets  the windows of qual1661.sh's crop sheets, canvas px
  fit     IN scaled to cover the canvas and centre-cropped (LANCZOS; the driver's _cover), written to OUT (png)
Tools without an entry in edits() (cadence.py, dark.py, bands.py, bgstab.py) read any frame size and run unchanged;
bgstab.py scales every clip to 1344 px wide itself. Run with python -I."""
import json
import os
import sys
import types

PW, PH = 1344, 768  # the pictures the jobs are given; the frame the tools were written for
BOXES = {  # x, y, w, h of the 1344x768 picture
    "text": (1150, 300, 192, 192),
    "leaves": (0, 270, 192, 192),  # method.py: line 1's two still windows
    "fur": (100, 330, 320, 240),  # perframe.py BOX (line 4); crisp.py's head
    "eyes": (310, 395, 140, 70),
    "quill": (250, 328, 200, 72),  # crisp.py (line 5 and beside)
    "sign": (0, 0, 640, 224),  # sway.py: the top-left sign crop
}
SHEETS = {"quills": (240, 280, 240, 90), "eyes": (280, 340, 180, 90), "chest": (280, 480, 180, 110)}
MARGIN = 16  # perframe.py leaves this border out before it cuts its BOX
MODE = os.environ.get("T1661_PLACE", "fractions")
if MODE not in ("fractions", "content"):
    sys.exit(f"canvas1661: T1661_PLACE is fractions or content, not {MODE}")


def frac(box, cw, ch, even=False):
    """a box of the 1344x768 frame scaled by the same fractions of width and height, canvas px"""
    v = [round(box[0] * cw / PW), round(box[1] * ch / PH), round(box[2] * cw / PW), round(box[3] * ch / PH)]
    return [n // 2 * 2 for n in v] if even else v


def geometry(cw, ch):
    """the scale and the left / top cut of the cover fit of a PW x PH picture"""
    k = max(cw / PW, ch / PH)
    return k, (max(cw, round(PW * k)) - cw) // 2, (max(ch, round(PH * k)) - ch) // 2


def place(box, cw, ch, margin=0, part=False):
    """A box of the picture in canvas px; None when it is not whole inside the canvas less the margin.
    part: the part of it inside the canvas instead (even numbers), None under 64 px a side."""
    k, left, top = geometry(cw, ch)
    x, y, w, h = round(box[0] * k) - left, round(box[1] * k) - top, round(box[2] * k), round(box[3] * k)
    if part:
        x1, y1 = min(cw, x + w) // 2 * 2, min(ch, y + h) // 2 * 2
        x, y = max(0, x), max(0, y)
        x, y = x + x % 2, y + y % 2
        return [x, y, x1 - x, y1 - y] if x1 - x >= 64 and y1 - y >= 64 else None
    return [x, y, w, h] if x >= margin and y >= margin and x + w <= cw - margin and y + h <= ch - margin else None


def boxes(cw, ch):
    c = boxes_content(cw, ch)
    if MODE == "content":
        return dict(c, placement="content", note="T1661_PLACE=content (task 1633's placement, not the rule's fractions): " + c["note"])
    k, left, top = geometry(cw, ch)
    fx, fy = cw / PW, ch / PH
    b = {n: frac(BOXES[n], cw, ch) for n in ("eyes", "quill")}
    for n in ("text", "leaves"):  # as method.py's win() cuts them: the corner by both fractions, a square by the width's
        x, y, s, _ = BOXES[n]
        b[n] = [int(x * fx), int(y * fy), int(s * fx), int(s * fx)]
    x, y, w, h = BOXES["fur"]  # as perframe.py scales its BOX
    b["fur"] = [x * cw // PW, y * ch // PH, w * cw // PW, h * ch // PH]
    b["head"] = frac(BOXES["fur"], cw, ch)
    b["sign"] = frac(BOXES["sign"], cw, ch, even=True)
    note = [
        f"the clips were given the {PW}x{PH} pictures scaled x{k:.3f} to cover the canvas and centre-cropped ({left} px cut at "
        f"the left and right, {top} px at the top and bottom). T1661_PLACE=fractions (canvas1661.py), RULE-1661's crop sentence: "
        f"a box made for {PW}x{PH} is scaled by the same fractions of width and height (x{fx:.3f} across, x{fy:.3f} down); boxes "
        "are x,y,w,h in canvas px. They are the rule's crops, not the picture content of the 1344x768 boxes: in this canvas that "
        f"content is at text {c['text']}, leaves {c['leaves']}, fur {c['head']}, eyes {c['eyes']} (None: not whole inside it). So "
        "these rows compare BAL with B on this canvas only: not with a 1344x768 clip, not with task 1633's canvas rows (content).",
        f"Line 1: method.py's own scaling, text {b['text']}, leaves {b['leaves']} (square, the side by the width fraction).",
        f"Line 4: perframe.py's own scaling of its BOX, {b['fur']}.",
        f"Line 5: crisp.py eyes {b['eyes']}.",
        f"KD camera slide: sway.py on {b['sign']}.",
    ]
    return dict(
        b, canvas=[cw, ch], scale=round(k, 5), cut=[left, top], sign_share=1.0, placement="fractions",
        content={n: c[n] for n in ("text", "leaves", "fur", "head", "eyes", "quill", "sign")}, note=" ".join(note),
    )


def boxes_content(cw, ch):
    k, left, top = geometry(cw, ch)
    b = {n: place(BOXES[n], cw, ch) for n in ("text", "leaves", "eyes", "quill")}
    if not (b["text"] and b["leaves"]):
        b["text"] = b["leaves"] = None  # line 1 is both windows or neither
    b["fur"], b["head"] = place(BOXES["fur"], cw, ch, MARGIN), place(BOXES["fur"], cw, ch)
    b["sign"] = place(BOXES["sign"], cw, ch, part=True)
    share = b["sign"][2] * b["sign"][3] / (round(640 * k) * round(224 * k)) if b["sign"] else 0.0
    note = [
        f"the clips were given the {PW}x{PH} pictures scaled x{k:.3f} to cover the canvas and centre-cropped ({left} px cut at "
        f"the left and right, {top} px at the top and bottom). Frame size and boxes follow the canvas (canvas1661.py); "
        "boxes are x,y,w,h in canvas px and hold the picture content of the rule's boxes; px figures are canvas px.",
        f"Line 1: method.py's windows text {b['text']}, leaves {b['leaves']}."
        if b["text"]
        else "Line 1: its text and leaves windows are not whole inside this canvas; read on each clip's own still pixels (method.py static_still).",
        f"Line 4: perframe.py BOX {b['fur']}."
        if b["fur"]
        else "Line 4: the fur box is not inside this canvas; perframe.py on the whole frame.",
        f"Line 5: crisp.py eyes {b['eyes']}."
        if b["eyes"]
        else "Line 5: the eyes window is not inside this canvas; crisp.py on the whole frame.",
        f"KD camera slide: sway.py on {b['sign']}, {100 * share:.0f}% of the sign crop."
        if b["sign"]
        else "KD camera slide: no sign crop in this canvas.",
    ]
    return dict(b, canvas=[cw, ch], scale=round(k, 5), cut=[left, top], sign_share=round(share, 3), note=" ".join(note))


def sheets(cw, ch):
    if MODE == "fractions":
        return {n: frac(v, cw, ch) for n, v in SHEETS.items()}
    s = {n: place(v, cw, ch) for n, v in SHEETS.items()}
    side = min(cw, ch) // 2
    return {n: v for n, v in s.items() if v} or {"centre": [(cw - side) // 2, (ch - side) // 2, side, side]}


def edits(tool, cw, ch):
    """(text, replacement, times it must be found) for a tool; BOX and WIN of the environment are set here too"""
    b = boxes(cw, ch)
    if tool == "steps1429.py":
        return [("W, H = 1344, 768", f"W, H = {cw}, {ch}", 1)]
    if tool == "measure1345.py":
        return [("W, H, FPS = 1344, 768, 24", f"W, H, FPS = {cw}, {ch}, 24", 1)]
    if tool == "pulse1432.py":
        return [("W, H, T0 = 1344, 768, 24", f"W, H, T0 = {cw}, {ch}, 24", 1)]
    if tool == "method.py":
        if MODE == "fractions":
            return []  # its own scaling of the two windows is the rule's fractions
        if not b["text"]:
            return []  # its static_text and static_leaves are then not the picture's windows and are not read
        (tx, ty, ts, _), (lx, ly, ls, _) = b["text"], b["leaves"]
        return [
            ("sx, sy = w / 1344.0, h / 768.0", "sx, sy = 1.0, 1.0", 1),
            ("win(1150, 300, 192)", f"win({tx}, {ty}, {ts})", 1),
            ("win(0, 270, 192)", f"win({lx}, {ly}, {ls})", 1),
        ]
    if tool == "perframe.py":
        if MODE == "fractions":
            return []  # BOX of the environment stays in 1344x768 units: its own scaling is the rule's fractions
        if not b["fur"]:
            os.environ.pop("BOX", None)  # the whole frame
            return []
        os.environ["BOX"] = ",".join(map(str, b["fur"]))
        return [("bx, bw = bx * w // 1344, bw * w // 1344; by, bh = by * h // 768, bh * h // 768", "pass", 1)]
    if tool == "crisp.py":
        wins = {n: b[n] for n in ("eyes", "quill", "head") if b[n]} if b["eyes"] else {"frame": [0, 0, cw, ch]}
        os.environ["WIN"] = ";".join(f"{n}:" + ",".join(map(str, v)) for n, v in wins.items())
        return [("1344, 768", f"{cw}, {ch}", 3)]
    if tool == "sway.py":
        if not b["sign"]:
            sys.exit(f"canvas1661: no part of the sign crop is inside {cw}x{ch}")
        x, y, w, h = b["sign"]
        return [
            ('"crop=640:224:0:0"', f'"crop={w}:{h}:{x}:{y}"', 1),
            (".reshape(-1,224,640)", f".reshape(-1,{h},{w})", 1),
        ]
    if tool == "crops.py":
        return [
            ("1344, 768)", f"{cw}, {ch})", 1),
            ("im.width / 1344, im.height / 768", f"im.width / {cw}, im.height / {ch}", 1),
        ]
    return []


def patched(tool, cw, ch):
    src = open(tool).read()
    for old, new, n in edits(os.path.basename(tool), cw, ch):
        if src.count(old) != n:
            sys.exit(f"canvas1661: {tool} has {old!r} {src.count(old)} times, not {n}: not run")
        src = src.replace(old, new)
    return src


def fit(cw, ch, src, out):
    from PIL import Image

    p = Image.open(src).convert("RGB")
    if p.size != (cw, ch):
        k = max(cw / p.width, ch / p.height)
        big = p.resize((max(cw, round(p.width * k)), max(ch, round(p.height * k))), Image.LANCZOS)
        left, top = (big.width - cw) // 2, (big.height - ch) // 2
        p = big.crop((left, top, left + cw, top + ch))
    p.save(out + ".tmp.png")
    os.replace(out + ".tmp.png", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if (
        len(a) < 2
        or a[0][:1] != "c"
        or not all(v.isdigit() and int(v) > 0 for v in a[0][1:].split("x"))
        or a[0].count("x") != 1
    ):
        sys.exit(__doc__)
    CW, CH = (int(v) for v in a[0][1:].split("x"))
    if a[1] == "boxes":
        print(json.dumps(boxes(CW, CH)))
    elif a[1] == "sheets":
        print(" ".join(f"{n}:" + ",".join(map(str, v)) for n, v in sheets(CW, CH).items()))
    elif a[1] == "fit" and len(a) == 4:
        fit(CW, CH, a[2], a[3])
    elif a[1] == "run" and len(a) >= 3:
        code = compile(patched(a[2], CW, CH), a[2], "exec")
        main = types.ModuleType("__main__")
        main.__file__ = a[2]
        sys.modules["__main__"] = main
        sys.argv = a[2:]
        exec(code, main.__dict__)
    else:
        sys.exit(__doc__)
