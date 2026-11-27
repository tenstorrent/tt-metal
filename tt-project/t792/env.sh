# t792 CPU env: this worktree's Python against the t764 build (dd353bb06b04: same C++ as ltx-rt f5a3c0431f34,
# the two differ only in models/tt_dit/utils/cache.py and its test). Source it from the t792 worktree.
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
