import os, sys
from PIL import Image, ImageDraw
# usage: [HALF=left] montage1966.py out.png dir tag1 tag2 ...  (right half = card clip, HALF=left = hybrid/plain twin; frames 24,120,last)
out, d, *tags = sys.argv[1:]
W=560; rows=[]
for t in tags:
    ims=[]
    for f in ("f24","f120","flast"):
        im=Image.open(f"{d}/{t}-{f}.png"); w,h=im.size
        c=im.crop((0,0,w//2,h)) if os.environ.get('HALF')=='left' else im.crop((w//2,0,w,h)); c=c.resize((W,int(h*W/(w//2))))
        ImageDraw.Draw(c).text((5,h*W//(w//2)-14),f"{t} {f}",fill=(255,255,0))
        ims.append(c)
    row=Image.new("RGB",(W*3,ims[0].height))
    for i,c in enumerate(ims): row.paste(c,(i*W,0))
    rows.append(row)
M=Image.new("RGB",(W*3,sum(r.height for r in rows)))
y=0
for r in rows: M.paste(r,(0,y)); y+=r.height
M.save(out)
