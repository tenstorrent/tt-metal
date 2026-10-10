# t345
Code: commit ba3636df5ee on local branch ttp/t345-land (from origin/ttp/t48-ltx25-integrated), not yet landed.
blx01: /var/tmp/fasth3/t345/drv345.sh (copy of t339 driver): builds worktree t345/b at ba3636df5ee, submits
run345.sh (unit test only, -t 600, setsid+trap) when no other smarton job runs (t343 is ahead), reruns once on drop,
then removes t345/b and jit. Results: t345/drv345.log, run_job<id>.log, unit_job<id>.log, marker t345/drv345.done.
Next: read marker; if PASSED x4, `git switch ttp/t345-land && ttp push --detach`; then delete /var/tmp/fasth3/t345.
Run 1367: first driver run built OK but never submitted (drv345.sh pointed at run339.sh/env339.yaml; fixed via sed). Relaunched 05:10 PDT; old log/marker kept as *.1.
