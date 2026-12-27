# Extended checkpoint replay

Use the [Galaxy setup](blaze.md) and a complete [checkpoint recording](../reference/golden.py)
in `M5_GOLDEN`. Run each width separately on an idle host.

```bash
for budget in 2560 10240; do
    PREFILL_FORWARD_TOKENS_BUDGET="$budget" bash "$pkg/scripts/galaxy.sh" \
        python -m pytest "$pkg/tests/pipeline/test_blaze.py" -sxq
done
```

The default is eager. Set `M5_TIMED_TRACE=1` to check traces. With F4 and a
complete first chunk, `M5_CHECK_F4_LAYERS=1` compares each lane and its routing
against serial execution.

Use `M5_REAL_REPLAY` with complete 2,560-token chunks and
`M5_REPLAY_ALL_POSITIONS=1` to check high-margin predictions. Keep the original
checkpoint and `M5_STORED_REPLAY` separate. The [stored-weight control](../scripts/stored_replay.py)
must identify the parent run, projection recipe, source files and digests. Only
the original checkpoint sets the target tokens and margins. A matching stored
control helps attribute error to conversion or device execution.
