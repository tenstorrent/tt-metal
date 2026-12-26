# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixed GPQA run and request contracts. Legacy jobs use an unversioned 64K cap."""

PROTOCOL = "cascade2-a3-128k-stream-ids"
MAX_TOKENS = 131072
USERS = 7


def validate_protocol(run):
    assert run["suite"] in ("gpqa10", "gpqa198")
    assert run["temperature"] == 1 and run["top_p"] == 0.95 and run["top_k"] == -1
    assert run["thinking"] == "server default"
    if "gpqa_protocol" not in run:
        assert run["max_tokens"] == 65536
        assert run["users"] == (10 if run["suite"] == "gpqa10" else 14)
    else:
        assert run["gpqa_protocol"] == PROTOCOL
        assert run["max_tokens"] == MAX_TOKENS and run["users"] == USERS


def validate_stream_ids(record):
    assert record["request"]["return_token_ids"] is True
    assert record["prompt_prefix_length"] == 0
    for field, key in (("prompt_suffix_ids", "prompt_tokens"), ("token_ids", "completion_tokens")):
        ids = record[field]
        assert isinstance(ids, list) and len(ids) == record["usage"][key] > 0
        assert all(type(i) is int and i >= 0 for i in ids)


def validate_request(run, record):
    validate_protocol(run)
    request = record["request"]
    assert request["stream"] and request["stream_options"]["include_usage"]
    assert request["temperature"] == 1 and request["top_p"] == 0.95 and request["top_k"] == -1
    assert not request.get("chat_template_kwargs")
    if "gpqa_protocol" not in run:
        assert request["max_tokens"] == 65536
        assert not request.get("return_token_ids")
    else:
        assert request["max_tokens"] == MAX_TOKENS
        validate_stream_ids(record)
