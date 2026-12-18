# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Ask the Galaxy one question with the OpenAI SDK and the supplied server certificate."""

import getpass
import os
import ssl
import sys
from pathlib import Path

import httpx
from openai import OpenAI

HERE = Path(__file__).resolve().parent


def main() -> None:
    endpoint = (HERE / "endpoint.txt").read_text().strip()
    key = os.environ.get("GLM54_KEY") or getpass.getpass("Galaxy access key: ")
    prompt = " ".join(sys.argv[1:]) or "What is the capital of France?"
    tls = ssl.create_default_context(cafile=HERE / "glm54.pem")
    with OpenAI(
        api_key=key,
        base_url=endpoint + "/v1",
        http_client=httpx.Client(verify=tls, trust_env=False),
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
