# Task 2071: exabox /data/smarton/fasth3 clean-up (2026-12-17)

Route: `ttp lock exabox -- tt-project/harness/bin/fasth3-exabox-conn ssh '<cmd>'`, short calls only; long work
runs as a background process on the login node (no Slurm job), logs inside /data/smarton/fasth3.

- df /data before (12:13 PST): 82,037,140,224 KB used, 3,862,205,696 KB free, 96%.
- Replies on ttproject's note 12c73cc4f8828be1: first 6e5b9ae9e5392b48, second 5fecb7a12388ebcc (t1451 gone).
- Removal script on exabox: /data/smarton/fasth3/t2071-rm.sh (copy: rm-remote.sh here, sha256 2f02c5b15301a9d7...),
  log t2071-rm.log, pid file t2071-rm.pid. Phase 1 list: dit_cache models t1451 trees jit cpm-cache uv-cache
  python_env ccache. Removed by 12:28 PST: dit_cache (298,590 MiB), models (218,338 MiB), t1451 (120,958 MiB).
- Manifest of result folders (score runs t789 t832 t1029 t772 t793): t2071-manifest.sizes / .sha256 / .done on
  exabox (manifest-remote.sh here). compare.py checks them against the host (data/exabox/<run>,
  state/fasth3-score/exabox/<dir>, data/t<N>, tt-project/t<N>).
- Plan for the rest: result files not on the host go to /home/smarton/fasth3/data/exabox-keep/ (ledger entry on
  blx04, 14 d), then runs, score, t789, t832, t1029 are removed; t48 (a tree with build), t1424/in (packed trees),
  vbench_env, vbench_cache are removed; kept: bin, nodes, uv-python (fh-score-env.sh needs it), folders under
  100 MB (t778, t417, t772, t793, t1110, t160, t482, t496, score-nodes), loose small files.
- Ledger: close 7943, 8180, 8456 (t1451), 7750 (t1424 packed trees), edit 6362 and 6401 to what is left.
- Then: STAGED.md note, last reply on the note, result.json.
