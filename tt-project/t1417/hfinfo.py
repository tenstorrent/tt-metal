"""Print Hugging Face metadata of a model repo: dates, files (size, sha256, the commit that last touched each) and its commit history.

Metadata only; no file is fetched. Usage: hfinfo.py <repo> [<file regex>]; `hfinfo.py --author <name>` lists an author's models.
"""
import re
import sys

from huggingface_hub import HfApi

api = HfApi()
if sys.argv[1] == "--author":
    for m in api.list_models(author=sys.argv[2], full=True):
        print(m.id, "created", m.created_at, "modified", m.last_modified, "downloads", m.downloads)
    sys.exit(0)
repo = sys.argv[1]
pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else ".")
info = api.model_info(repo, files_metadata=True)
print("REPO", repo, "created", info.created_at, "modified", info.last_modified, "sha", info.sha, "gated", info.gated)
names = [s.rfilename for s in info.siblings if pat.search(s.rfilename)]
last = {}
for i in range(0, len(names), 50):
    for p in api.get_paths_info(repo, names[i : i + 50], expand=True):
        c = p.last_commit
        last[p.path] = (c.date, c.oid[:10], c.title) if c else None
for s in info.siblings:
    if s.rfilename in last:
        lfs = s.lfs or {}
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        print("FILE", s.rfilename, s.size, sha, "last commit", last[s.rfilename])
for c in api.list_repo_commits(repo):
    print("COMMIT", c.created_at, c.commit_id[:10], (c.title or "")[:120])
