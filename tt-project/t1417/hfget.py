"""Fetch named files of a Hugging Face model repo at a revision into a new, empty folder (task 1417). Usage: hfget.py <repo> <revision> <dir> <file>..."""
import os
import sys

from huggingface_hub import hf_hub_download

repo, rev, out = sys.argv[1:4]
os.makedirs(out, exist_ok=False)
for name in sys.argv[4:]:
    print(hf_hub_download(repo, name, revision=rev, local_dir=out))
