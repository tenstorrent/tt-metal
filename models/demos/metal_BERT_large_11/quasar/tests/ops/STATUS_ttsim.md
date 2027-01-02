# BERT-Large Quasar per-op tests on ttsim

All 25 cases: 25 passed, 0 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-18, commit 2f25b5677d6 + uncommitted changes in quasar/, ttsim 989ca645 (libttsim.so built 2026-12-18 10:31 UTC), grid end 3,2, all 25 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `BERT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 1 |  |  |  |  |
| [ttnn.bcast](test_bcast.py) | 1 |  |  |  |  |
| [ttnn.embedding](test_embedding.py) | 3 |  |  |  |  |
| [ttnn.gelu](test_gelu.py) | 1 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 1 |  |  |  |  |
| [ttnn.experimental.nlp_concat_heads](test_nlp_concat_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 4 |  |  |  |  |
| [ttnn.scale_mask_softmax_in_place](test_scale_mask_softmax_in_place.py) | 1 |  |  |  |  |
| [ttnn.transformer.split_query_key_value_and_split_heads](test_split_query_key_value_and_split_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 1 |  |  |  |  |
