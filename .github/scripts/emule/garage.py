#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Move a file through the in-cluster Garage S3 store, the store and credentials
tt-metal's build already uses for ccache. emule-l2-nightly.yaml hands tt-emule-blaze
(a private repository) and the build made from it between its jobs this way: they
never become GitHub artifacts, which in this public repository anyone signed in could
download.

  garage.py put <file> <key>   upload in parts of at most 1 GiB, plus <key>.parts
  garage.py get <key> <file>   download the parts and join them
  garage.py rm <key>           delete the parts and <key>.parts
  garage.py probe <key>        write, read back and delete a small object

Env: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, GARAGE_BUCKET,
     GARAGE_ENDPOINT (default: the in-cluster service).

Standard library only, with its own SigV4 signing: the runners' curl (7.81) signs
Garage requests wrongly. Connects directly, never through an HTTP proxy.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import http.client
import os
import sys
import time
import urllib.parse

PART = 1 << 30
CHUNK = 1 << 20
REGION, SERVICE = "garage", "s3"


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sign(method, host, path, access, secret, now=None, payload_hash="UNSIGNED-PAYLOAD"):
    """SigV4 headers for a request with no query string."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    day = now.strftime("%Y%m%d")
    canonical_uri = urllib.parse.quote(path, safe="/-_.~")
    headers = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
    signed = ";".join(sorted(headers))
    canonical = "\n".join(
        [method, canonical_uri, "", *(f"{k}:{headers[k]}" for k in sorted(headers)), "", signed, payload_hash]
    )
    scope = f"{day}/{REGION}/{SERVICE}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = _hmac(_hmac(_hmac(_hmac(("AWS4" + secret).encode(), day), REGION), SERVICE), "aws4_request")
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers[
        "Authorization"
    ] = f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={signed}, Signature={signature}"
    return headers


class Garage:
    def __init__(self):
        try:
            self.access = os.environ["AWS_ACCESS_KEY_ID"]
            self.secret = os.environ["AWS_SECRET_ACCESS_KEY"]
            self.bucket = os.environ["GARAGE_BUCKET"]
        except KeyError as e:
            sys.exit(f"garage.py: {e.args[0]} not set")
        url = urllib.parse.urlsplit(os.environ.get("GARAGE_ENDPOINT", "http://garage.garage.svc.cluster.local:3900"))
        self.host, self.netloc = url.hostname, url.netloc
        self.port = url.port or 80

    def request(self, method, key, body=None, length=None, out=None):
        """One request, retried; returns the body (or streams it to `out`)."""
        path = f"/{self.bucket}/{key}"
        for attempt in range(6):
            conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
            try:
                headers = sign(method, self.netloc, path, self.access, self.secret)
                if length is not None:
                    headers["Content-Length"] = str(length)
                if body is not None and hasattr(body, "seek"):
                    body.seek(0)
                conn.request(method, urllib.parse.quote(path, safe="/-_.~"), body=body, headers=headers)
                resp = conn.getresponse()
                if resp.status // 100 == 2:
                    if out is not None:
                        while chunk := resp.read(CHUNK):
                            out.write(chunk)
                        return b""
                    return resp.read()
                text = resp.read().decode("utf-8", "replace")
                code = _tag(text, "Code")
                if resp.status < 500 and resp.status != 429:
                    raise RuntimeError(f"Garage {method} {key}: HTTP {resp.status} {code} {_tag(text, 'Message')}")
                err = f"HTTP {resp.status} {code}"
            except (OSError, http.client.HTTPException) as e:
                err = str(e)
            finally:
                conn.close()
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Garage {method} {key}: {err}")


def _tag(xml, name):
    a, b = xml.find(f"<{name}>"), xml.find(f"</{name}>")
    return xml[a + len(name) + 2 : b] if a >= 0 and b > a else ""


class _Slice:
    """A file-like view of [start, start+size) of a file, for one part's upload."""

    def __init__(self, f, start, size):
        self.f, self.start, self.size, self.pos = f, start, size, 0

    def seek(self, _):
        self.pos = 0
        self.f.seek(self.start)

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        data = self.f.read(n)
        self.pos += len(data)
        return data


def main(argv):
    if len(argv) < 2 or argv[0] not in ("put", "get", "rm", "probe"):
        sys.exit("usage: garage.py put <file> <key> | get <key> <file> | rm <key> | probe <key>")
    g, cmd = Garage(), argv[0]
    if cmd == "put":
        path, key = argv[1], argv[2]
        size = os.path.getsize(path)
        names = []
        with open(path, "rb") as f:
            for i, start in enumerate(range(0, max(size, 1), PART)):
                n = min(PART, size - start)
                name = f"part.{i:03d}"
                g.request("PUT", f"{key}.{name}", body=_Slice(f, start, n), length=n)
                names.append(name)
        g.request("PUT", f"{key}.parts", body="\n".join(names).encode())
        print(f"uploaded {len(names)} part(s), {size} bytes, to {g.bucket}/{key}")
    elif cmd == "get":
        key, path = argv[1], argv[2]
        names = g.request("GET", f"{key}.parts").decode().split()
        with open(path, "wb") as out:
            for name in names:
                g.request("GET", f"{key}.{name}", out=out)
        print(f"downloaded {os.path.getsize(path)} bytes from {g.bucket}/{key}")
    elif cmd == "rm":
        key = argv[1]
        try:
            names = g.request("GET", f"{key}.parts").decode().split()
        except RuntimeError:
            names = []
        for name in names + ["parts"]:
            try:
                g.request("DELETE", f"{key}.{name}")
            except RuntimeError as e:
                print(e, file=sys.stderr)
        print(f"deleted {g.bucket}/{key}")
    else:
        key = argv[1]
        g.request("PUT", key, body=b"ok")
        if g.request("GET", key) != b"ok":
            sys.exit("Garage probe: read back a different value")
        g.request("DELETE", key)
        print(f"Garage {g.netloc}/{g.bucket}: write, read back and delete OK")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except RuntimeError as e:
        sys.exit(str(e))
