"""Per-clip stage times of the t697 jobs: python3 -I times697.py [data dir]"""
import glob, json, os, sys

D = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t697"
print("job tag wall enc denoise step1 steps2-4 vae audio other ops video_sha")
for j in ["cold", "base", "base8k", "base2", "prof", "names"]:
    for f in sorted(glob.glob(f"{D}/out_{j}/gen_*.json")):
        d = json.load(open(f))
        s = d["sections"]
        st = [x["s"] for x in d["steps"]]
        print(j, d["tag"], f'{d["wall_s"]:.2f}', f'{s["encoder"]["s"]:.2f}', f'{s["denoising"]["s"]:.2f}',
              f'{st[0]:.2f}', "/".join(f"{x:.2f}" for x in st[1:]), f'{s["vae"]["s"]:.2f}',
              f'{s["audio"]["s"]:.2f}', f'{d["other_s"]:.2f}', d["op1"] - d["op0"], d["video_sha256"][:10])
