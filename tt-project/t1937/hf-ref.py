"""task 1937: sha256 and size that public Hugging Face gives for MiniMaxAI/MiniMax-H3 transformer_ref/* (metadata only, no download)."""
from huggingface_hub import HfApi
info = HfApi().model_info("MiniMaxAI/MiniMax-H3", files_metadata=True)
print("repo", info.id, "private", info.private, "gated", info.gated, "sha", info.sha)
for s in sorted(info.siblings, key=lambda s: s.rfilename):
    if s.rfilename.startswith("transformer_ref/"):
        sha = s.lfs.sha256 if s.lfs else "blob:" + str(s.blob_id)
        print(f"{sha}\t{s.size}\t{s.rfilename}")
