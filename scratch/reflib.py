"""What the inventory scripts share: the tip they compare with, the notes paths, one way to call git."""
import re
import subprocess

TIP = "origin/ltx-rt"
NOTES = re.compile(r"^(tmp/|tt-project/|scratch/|READY_[^/]*[.]md$)|(^|/)NOTES[.]md$")


def git_proc(*a, inp=None, env=None, check=False, errors=None):
    """Run git and return the finished process.  `check`: exit with git's stderr when it fails."""
    p = subprocess.run(["git", *a], input=inp, capture_output=True, text=True, env=env, errors=errors)
    if check and p.returncode:
        raise SystemExit(f"git {a}: {p.stderr}")
    return p


def code_files(commit):
    """The files a commit changes outside the notes paths."""
    out = git_proc("show", "--no-renames", "--format=", "--name-only", commit, check=True).stdout.split("\n")
    return [f for f in out if f and not NOTES.search(f)]
