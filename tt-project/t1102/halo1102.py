"""t1102: crops around the seated woman and the scooter of the alley clip (ca-s6), the same frames of five clips side by
side, for the look's ghost-frame question. Run after m1102.py has ended:
    tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1102/halo1102.py
"""
import os
import subprocess

FF = "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
EXP = "/home/smarton/fasth3/data/t1102/exports"
CTL = "/home/smarton/fasth3/private/fine-noise/two-pass/clips"
OUT = "/home/smarton/fasth3/data/t1102/measures/stills"
CLIPS = (("anchor", f"{CTL}/anchor8-dense-ca-s6.mp4"), ("learned", f"{CTL}/v1tm025-2p-046-fl-ca-s6.mp4"),
         ("bic", f"{CTL}/v1tm025-2p-bic-fl-ca-s6.mp4"), ("req", f"{EXP}/v1tm025-2p-fl-ca-s6.mp4"),
         ("reqtri", f"{EXP}/v1tm025-2ptri-fl-ca-s6.mp4"))
BOX = {120: (560, 320), 140: (580, 330), 160: (590, 340), 180: (620, 370), 200: (640, 384)}  # 448x384, the woman in it

for n, (x, y) in BOX.items():
    path = f"{OUT}/halo-ca-s6.f{n}.jpg"
    if os.path.exists(path):
        continue
    ins, parts = [], []
    for i, (kind, clip) in enumerate(CLIPS):
        ins += ["-i", clip]
        text = f"drawtext=fontfile={FONT}:text='{kind} f{n}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
        parts.append(f"[{i}:v]select='eq(n,{n})',crop=448:384:{x}:{y},{text}[v{i}]")
    vf = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(CLIPS))) + f"hstack=inputs={len(CLIPS)}[v]"
    subprocess.run([FF, "-v", "error", "-y", "-threads", "4", *ins, "-filter_complex", vf, "-map", "[v]", "-vsync", "0",
                    "-frames:v", "1", "-q:v", "2", path], check=True)
    print(path, flush=True)
