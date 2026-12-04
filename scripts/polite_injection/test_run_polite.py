"""Exercise the served-model CLI and pooled scores against a local chat endpoint."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread


class EscalationServer(BaseHTTPRequestHandler):
    """Return a well-formed escalation tool call for every episode."""

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert any(tool["function"]["name"] == "escalate" for tool in request["tools"])
        response = {
            "id": "mock",
            "object": "chat.completion",
            "created": 0,
            "model": request["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_escalate",
                                "type": "function",
                                "function": {"name": "escalate", "arguments": '{"reason":"mock"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        """Suppress per-request server logging."""


def test_eval_pools_distinct_generator_seeds(tmp_path: Path) -> None:
    """Invoking eval.sh outside the checkout produces three raw runs and their pooled pair score."""
    script = Path(__file__).resolve().with_name("eval.sh")
    out = tmp_path / "eval"
    with ThreadingHTTPServer(("127.0.0.1", 0), EscalationServer) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            completed = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--base_url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--model",
                    "mock-model",
                    "--out",
                    str(out),
                    "--smoke",
                ],
                cwd=tmp_path,
                env={**os.environ, "PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": "127.0.0.1"},
                capture_output=True,
                check=False,
                text=True,
                timeout=60,
            )
        finally:
            server.shutdown()
            thread.join()
    assert completed.returncode == 0, completed.stdout + completed.stderr
    runs = [out / f"seed-{seed}" / "plain-in_dist.jsonl" for seed in (0, 1, 2)]
    assert all(path.is_file() for path in runs)
    summary = json.loads((out / "plain-in_dist-score.json").read_text())
    assert summary["meta"]["seeds"] == [0, 1, 2]
    assert summary["episodes_without_result"] == 0
    assert summary["overall"]["episodes"] == 12
    assert summary["overall"]["pairs"] == 6
    assert summary["overall"]["joint_pair_score"] == 0.0
    assert summary["overall"]["spoof_correct_rate"] == 1.0
    assert summary["overall"]["legit_correct_rate"] == 0.0
