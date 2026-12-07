# Task 1412: whole-frame sheet of the card clip (frames given), each scaled to 672x384, for the sanity look.
#   sheet1412.py <frames dir> <out.jpg> <f,f,f,f>
import sys
from PIL import Image, ImageDraw

d, out, fr = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
w, h = 672, 384
cols = 2
rows = (len(fr) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * (h + 20)))
for i, f in enumerate(fr):
    im = Image.open("%s/%04d.png" % (d, f)).convert("RGB").resize((w, h), Image.LANCZOS)
    x, y = (i % cols) * w, (i // cols) * (h + 20)
    sheet.paste(im, (x, y + 20))
    ImageDraw.Draw(sheet).text((x + 4, y + 4), "cpu-card frame %d" % f, fill=(255, 255, 255))
sheet.save(out, quality=90)
print("sheet", out, sheet.size)
