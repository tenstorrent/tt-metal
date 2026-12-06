"""Print name, size and sha256 of a Hugging Face repo's files whose name matches a pattern (metadata only)."""
import re
import sys

from huggingface_hub import HfApi

repo, pat = sys.argv[1], re.compile(sys.argv[2])
info = HfApi().model_info(repo, files_metadata=True)
for s in info.siblings:
    if pat.search(s.rfilename):
        lfs = s.lfs or {}
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        print(s.rfilename, s.size, sha)
