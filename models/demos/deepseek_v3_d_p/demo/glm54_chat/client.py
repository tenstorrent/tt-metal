# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Ask the Galaxy one question with the OpenAI SDK through your SSH tunnel."""

import getpass
import os
import sys

import httpx
from openai import OpenAI


def main() -> None:
    key = os.environ.get("GLM54_KEY") or getpass.getpass("Galaxy access key: ")
    prompt = " ".join(sys.argv[1:]) or "What is the capital of France?"
    with OpenAI(
        api_key=key,
        base_url="http://127.0.0.1:8765/v1",
        http_client=httpx.Client(trust_env=False),
        max_retries=0,
    ) as client:
        events = client.chat.completions.create(
            model="glm-5.4-preview",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=96,
            stream=True,
        )
        for event in events:
            print(event.choices[0].delta.content or "", end="", flush=True)
        print()


if __name__ == "__main__":
    main()
