# SPDX-License-Identifier: Apache-2.0
"""Decoupled HTTP sandbox worker server compatible with RemoteHTTPSandbox."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from infer_evolve.sandbox.runner import SubprocessSandbox


def create_sandbox_server(
    host: str = "127.0.0.1",
    port: int = 9100,
    *,
    api_key: str = "",
    default_timeout_s: float = 60.0,
    memory_limit_mb: int = 2048,
) -> ThreadingHTTPServer:
    """Create a threaded HTTP sandbox worker serving ``GET /health`` and ``POST /run``."""
    runner = SubprocessSandbox(timeout_s=default_timeout_s, memory_limit_mb=memory_limit_mb)
    expected_auth = f"Bearer {api_key}" if api_key else ""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("INFER_EVOLVE_SANDBOX_QUIET", "") != "1":
                super().log_message(format, *args)

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "service": "infer-evolve-sandbox"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/run":
                self._send_json(404, {"error": "not found"})
                return
            if expected_auth and self.headers.get("Authorization", "") != expected_auth:
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json(400, {"error": "invalid payload length"})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                files = payload.get("files")
                entrypoint = str(payload.get("entrypoint", ""))
                timeout_s = float(payload.get("timeout_s", default_timeout_s))
                if not isinstance(files, dict) or not entrypoint:
                    self._send_json(400, {"error": "payload requires dict 'files' and str 'entrypoint'"})
                    return
                res = runner.run_python(
                    {str(k): str(v) for k, v in files.items()},
                    entrypoint,
                    timeout_s=min(timeout_s, default_timeout_s),
                )
                self._send_json(
                    200,
                    {
                        "exit_code": res.exit_code,
                        "stdout": res.stdout,
                        "stderr": res.stderr,
                        "timed_out": res.timed_out,
                    },
                )
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"sandbox worker error: {exc}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def serve_forever(
    host: str = "127.0.0.1",
    port: int = 9100,
    *,
    api_key: str = "",
    default_timeout_s: float = 60.0,
    memory_limit_mb: int = 2048,
) -> Tuple[str, int]:
    server = create_sandbox_server(
        host=host,
        port=port,
        api_key=api_key,
        default_timeout_s=default_timeout_s,
        memory_limit_mb=memory_limit_mb,
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"[InferEvolve Sandbox] Listening on http://{bound_host}:{bound_port} (POST /run, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return str(bound_host), int(bound_port)
