# SPDX-License-Identifier: Apache-2.0
"""Run only inside the isolated container. Proxy Vibe's local chat calls over stdin/stdout."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Chat(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        size = int(self.headers["Content-Length"])
        if not 0 < size <= 4 * 1024**2:
            return self.send_error(413)
        payload = json.loads(self.rfile.read(size))
        print(json.dumps({"request": payload}), flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if payload.get("stream") else "application/json")
        self.end_headers()
        for line in sys.stdin.buffer:
            if line == b".\n":
                return
            self.wfile.write(line)


def main():
    args = json.loads(sys.stdin.buffer.readline())
    server = HTTPServer(("127.0.0.1", 0), Chat)
    home = Path("/atlas/home")
    home.mkdir()
    os.environ["VIBE_HOME"] = str(home)
    (home / "config.toml").write_text(
        f"""
active_model = "nano"
api_timeout = {args['timeout']}
enable_telemetry = false
enable_update_checks = false
enable_connectors = false
enable_subagents = false
api_stream_idle_timeout = 0
disabled_tools = ["web_search", "web_fetch", "ask_user_question"]
[[providers]]
name = "local"
api_base = "http://127.0.0.1:{server.server_port}/v1"
api_style = "openai"
reasoning_field_name = "reasoning"
[[models]]
alias = "nano"
name = {json.dumps(args['model'])}
provider = "local"
thinking = "max"
thinking_levels = ["low","high","max"]
max_context_length = {args['context']}
auto_compact_threshold = {args['context'] * 7 // 10}
supports_images = false
temperature = 1.0
top_p = 1.0
"""
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = subprocess.run(
        [
            "/atlas/python/bin/vibe",
            "--thinking",
            "max",
            "--max-turns",
            str(args["max_turns"]),
            "--time-limit",
            str(args["time_limit"]),
            "-p",
            args["prompt"],
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    print(json.dumps({"exit": process.returncode, "text": process.stdout.decode()}), flush=True)


if __name__ == "__main__":
    main()
