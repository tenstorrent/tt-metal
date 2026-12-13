"""List the Flash repo's files with sizes and LFS sha256, without any token (public read)."""
import json, sys
from huggingface_hub import HfApi
repo = "VideoRebirthAI/hyperflow-h3-flash"
api = HfApi(token=False)
info = api.model_info(repo, files_metadata=True, token=False)
rows = []
for s in info.siblings:
    rows.append({"path": s.rfilename, "size": s.size, "sha256": (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None), "blob": s.blob_id})
out = {"repo": repo, "sha": info.sha, "private": info.private, "gated": info.gated, "last_modified": str(info.last_modified), "files": rows}
json.dump(out, open(sys.argv[1], "w"), indent=1)
tot = {}
for r in rows:
    top = r["path"].split("/")[0] if "/" in r["path"] else "."
    tot[top] = tot.get(top, 0) + (r["size"] or 0)
print("sha", info.sha, "private", info.private, "gated", info.gated, "modified", info.last_modified)
for k, v in sorted(tot.items()):
    print(f"{k}: {v/1e9:.3f} GB, {sum(1 for r in rows if (r['path'].split('/')[0] if '/' in r['path'] else '.')==k)} files")
