"""t1036: a closer cut for the AI's look: frames 150-155 of one clip, a small window at 6x, 3x2 tiles.
  closer1036.py <stem> <cx> <cy> [size, default 72] [zoom, default 6]   -> <result folder>/crops/closer/<stem>_<cx>_<cy>[_z<zoom>].jpg
The window is centred on (cx, cy) of the 1344x768 frame. The look rules (RULES.txt) are applied to these cuts too."""
import subprocess
import sys
from pathlib import Path

DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/single-pass")
stem, cx, cy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
size = int(sys.argv[4]) if len(sys.argv) > 4 else 72
zoom = int(sys.argv[5]) if len(sys.argv) > 5 else 6
x, y = max(0, min(1344 - size, cx - size // 2)), max(0, min(768 - size, cy - size // 2))
out = DEST / "crops" / "closer" / f"{stem}_{cx}_{cy}{'' if zoom == 6 else f'_z{zoom}'}.jpg"
vf = rf"select=between(n\,150\,155),crop={size}:{size}:{x}:{y},scale={size * zoom}:{size * zoom}:flags=lanczos,tile=3x2"
subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", "-i", str(DEST / f"{stem}.mp4"), "-vf", vf,
                "-frames:v", "1", "-q:v", "2", str(out)], check=True)
print(out)
