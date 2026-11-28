#!/usr/bin/env python
"""t915: one line with the first-pass numbers of a tag's last row in results.jsonl.  row915.py results.jsonl TAG"""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
r = [x for x in rows if x["tag"] == sys.argv[2]][-1]
print("%d frames, PSNR all %.2f dB, luma %.2f, chroma %.2f, worst frame luma %.2f, PCC %.4f, block-edge step ratio ours %.2f / Sol %.2f, CPU decode %.0f s"
      % (r["frames_compared"], r["psnr_all"], r["psnr_luma"], r["psnr_chroma"], r["psnr_luma_worst_frame"], r["pcc_all"],
         r.get("block_edge_step_ratio_ours") or 0, r.get("block_edge_step_ratio_sol") or 0, r.get("decode_s") or 0))
