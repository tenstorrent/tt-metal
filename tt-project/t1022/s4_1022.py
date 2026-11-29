"""t1022: bgstab residual of dense, arm T and arm S at 12 and 4 frames apart, each clip in its own mask (CPU only,
through fasth3-cpu). The 12-apart match slips on a faster pan over repeating detail (seeds 8, 16: NOTES.md), so a
pair that stands out 12 apart is read 4 apart too.
  python -I s4_1022.py <S clips folder> <out.jsonl> <seed> [<seed> ...]"""
import json, sys
import cv2
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t990")
import bgstab as B

CLIPS = {"dense": "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s%d.mp4",
         "T": "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s%d.mp4",
         "S": sys.argv[1] + "/S_s%d.mp4"}
cv2.setNumThreads(4)
with open(sys.argv[2], "a") as out:
    for s in map(int, sys.argv[3:]):
        for name, path in CLIPS.items():
            full = None
            for stride in (12, 4):
                an = B.analyze(path % s, stride, full); full = an["full"]
                st = B.stats(an, B.bg_mask(an))
                row = {"seed": s, "clip": name, "stride": stride, **{k: st.get(k) for k in ("swim_mean", "swim_p95", "cam_px", "mask_frac", "no_fit")}}
                print(json.dumps(row), flush=True); out.write(json.dumps(row) + "\n"); out.flush()
