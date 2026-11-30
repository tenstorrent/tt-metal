"""t1007: playable side-by-side mp4s of a label's seed pairs (dense left, Sol right, same frames, labelled in the
picture, h264 yuv420p, no audio) into the sheet folder's play/. CPU only; run under harness/bin/fasth3-cpu.
  python3 -I sbs1007.py <label>=<cell> [...]      e.g. qt8p=t2va-mystic025-t2v-15s-8-portrait
Skips the ones already there."""
import os, subprocess, sys

SHEET = "/home/smarton/fasth3/private/sol-mystic-15s-sheet"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def half(i, label, size):
    return (f"[{i}:v]scale={size}:flags=lanczos,pad=iw:ih+28:0:28:black,"
            f"drawtext=fontfile={FONT}:text='{label}':x=8:y=5:fontsize=18:fontcolor=white[h{i}]")


def main(args):
    os.makedirs(SHEET + "/play", exist_ok=True)
    for label, cell in (a.split("=") for a in args):
        size = "540:944" if cell.endswith("-portrait") else "644:368"
        for s in (0, 1, 2):
            out = f"{SHEET}/play/{label}.s{s}.mp4"
            if os.path.exists(out):
                continue
            fc = ";".join([half(0, f"dense  seed {s}", size), half(1, f"Sol  seed {s}", size), "[h0][h1]hstack=inputs=2[v]"])
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", f"{SHEET}/{cell}.dense_s{s}.mp4",
                            "-i", f"{SHEET}/{cell}.sol_s{s}.mp4", "-filter_complex", fc, "-map", "[v]", "-an",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", "-threads", "4", out + ".part.mp4"], check=True)
            os.replace(out + ".part.mp4", out)
            print("wrote", out, os.path.getsize(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
