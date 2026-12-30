import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bin"))

import tokspur_ag_mcp as ag_mcp  # noqa: E402
import tokspur_gemini_gateway as gw  # noqa: E402
from sdk.tokspur_antigravity import (  # noqa: E402
    LocalBearerAuthBridge,
    tokspur_agent_config,
)


class _MockTokspurOpenAIServer:
    """Ephemeral loopback mock of `tokspur serve` enforcing Bearer auth & anti-Origin checks."""

    def __init__(self, expected_key: str = "ts-test-secret-key") -> None:
        self.expected_key = expected_key
        self.last_request_body: dict | None = None
        self.next_tool_call: dict | None = None

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _check_security(self) -> bool:
                if self.headers.get("Origin"):
                    self.send_response(403)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return False
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {outer.expected_key}":
                    err = b'{"error":{"message":"invalid bearer key"}}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return False
                return True

            def do_GET(self):
                if not self._check_security():
                    return
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "tokspur", "object": "model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                if not self._check_security():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.last_request_body = payload

                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    if outer.next_tool_call:
                        tc = outer.next_tool_call
                        outer.next_tool_call = None
                        chunks = [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_stream_1",
                                                    "type": "function",
                                                    "function": {"name": tc["name"], "arguments": tc["args_part1"]},
                                                }
                                            ]
                                        }
                                    }
                                ]
                            },
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {"index": 0, "function": {"arguments": tc["args_part2"]}}
                                            ]
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                                "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
                            },
                        ]
                    else:
                        chunks = [
                            {"choices": [{"delta": {"content": "Hello from "}}]},
                            {
                                "choices": [{"delta": {"content": "tokspur Metal!"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                            },
                        ]
                    raw_sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                    encoded = raw_sse.encode("utf-8")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    self.wfile.flush()
                    return

                # Non-streaming response
                if outer.next_tool_call:
                    tc = outer.next_tool_call
                    outer.next_tool_call = None
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_sync_1",
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": tc["args_part1"] + tc["args_part2"],
                                },
                            }
                        ],
                    }
                    finish = "tool_calls"
                else:
                    last_content = payload["messages"][-1].get("content", "")
                    msg = {"role": "assistant", "content": f"Processed locally: {last_content[:120]}"}
                    finish = "stop"

                resp = json.dumps(
                    {
                        "id": "chatcmpl-tokspur",
                        "object": "chat.completion",
                        "model": "tokspur",
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class IntegrationTests(unittest.TestCase):
    def test_plugin_manifest_and_bundle_files(self) -> None:
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        allowed_fields = {
            "name",
            "description",
            "logo",
            "suggestedPrompts",
            "displayName",
            "version",
            "author",
            "homepage",
            "repository",
            "disabled",
        }
        self.assertTrue(set(manifest.keys()).issubset(allowed_fields))
        self.assertEqual(manifest["name"], "tokspur")
        self.assertTrue((ROOT / manifest["logo"]).is_file())
        self.assertTrue((ROOT / "mcp_config.json").is_file())
        self.assertTrue((ROOT / "skills" / "tokspur" / "SKILL.md").is_file())
        self.assertTrue((ROOT / "agents" / "tokspur-reviewer.md").is_file())
        self.assertTrue((ROOT / "rules" / "AGENTS.md").is_file())
        app_html = ROOT / "ui" / "dist" / "app.html"
        self.assertTrue(app_html.is_file())
        self.assertLess(app_html.stat().st_size, 10 * 1024 * 1024)

        # Regression guard: every literal DOM ID referenced in ui/src/app.ts must exist in template & built HTML
        app_ts_text = (ROOT / "ui" / "src" / "app.ts").read_text(encoding="utf-8")
        tmpl_text = (ROOT / "ui" / "src" / "template.html").read_text(encoding="utf-8")
        dist_text = app_html.read_text(encoding="utf-8")
        referenced_ids = set(re.findall(r"\$\(\s*'([^']+)'\s*\)", app_ts_text)) | set(
            re.findall(r"getElementById\(\s*'([^']+)'\s*\)", app_ts_text)
        )
        tmpl_ids = set(re.findall(r'id="([^"]+)"', tmpl_text))
        dist_ids = set(re.findall(r'id="([^"]+)"', dist_text))
        self.assertGreater(len(referenced_ids), 40)
        self.assertEqual(referenced_ids - tmpl_ids, set())
        self.assertEqual(referenced_ids - dist_ids, set())
        for btn_tag in re.findall(r"<button\b[^>]*>", tmpl_text):
            self.assertEqual(btn_tag.count('type="button"'), 1, f"Button tag must have single type='button': {btn_tag}")

    def test_gemini_gateway_translation_streaming_tools_and_csrf(self) -> None:
        mock_tokspur = _MockTokspurOpenAIServer(expected_key="gw-secret-token")
        os.environ["TOKSPUR_API_KEY"] = "gw-secret-token"
        gateway = gw.create_gateway_server(
            host="127.0.0.1",
            port=0,
            tokspur_url=mock_tokspur.base_url,
        )
        gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        gw_thread.start()
        gw_port = gateway.server_address[1]
        gw_base = f"http://127.0.0.1:{gw_port}"

        try:
            # 1. Anti-CSRF Origin header rejection
            bad_req = urllib.request.Request(
                f"{gw_base}/v1beta/models",
                headers={"Origin": "https://malicious.example"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                _LOOPBACK_OPENER.open(bad_req, timeout=3)
            self.assertEqual(ctx.exception.code, 403)

            # 2. Healthz & Model Catalog
            with _LOOPBACK_OPENER.open(f"{gw_base}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode())
            self.assertEqual(health["status"], "ok")
            self.assertTrue(health["upstream_reachable"])

            with _LOOPBACK_OPENER.open(f"{gw_base}/v1beta/models/tokspur", timeout=3) as resp:
                model_meta = json.loads(resp.read().decode())
            self.assertEqual(model_meta["name"], "models/tokspur")
            self.assertIn("streamGenerateContent", model_meta["supportedGenerationMethods"])

            # 3. Tool call round-trip + uppercase Gemini Schema normalization
            mock_tokspur.next_tool_call = {
                "name": "read_clause",
                "args_part1": '{"clause_id": ',
                "args_part2": '"3"}',
            }
            gen_payload = {
                "systemInstruction": {"parts": [{"text": "You are a precise legal assistant."}]},
                "contents": [{"role": "user", "parts": [{"text": "Read clause 3"}]}],
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": "read_clause",
                                "description": "Read a clause",
                                "parameters": {
                                    "type": "OBJECT",
                                    "propertyOrdering": ["clause_id"],
                                    "properties": {
                                        "clause_id": {"type": "STRING"},
                                        "note": {"type": "STRING", "nullable": True},
                                    },
                                    "required": ["clause_id"],
                                },
                            }
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
            }
            req = urllib.request.Request(
                f"{gw_base}/v1beta/models/tokspur:generateContent",
                data=json.dumps(gen_payload).encode(),
                headers={"Content-Type": "application/json", "x-goog-api-key": "any"},
                method="POST",
            )
            with _LOOPBACK_OPENER.open(req, timeout=5) as resp:
                gen_out = json.loads(resp.read().decode())

            # Verify uppercase OBJECT/STRING was normalized for tokspur upstream
            sent_schema = mock_tokspur.last_request_body["tools"][0]["function"]["parameters"]
            self.assertEqual(sent_schema["type"], "object")
            self.assertEqual(sent_schema["properties"]["clause_id"]["type"], "string")
            self.assertEqual(sent_schema["properties"]["note"]["type"], ["string", "null"])
            self.assertNotIn("propertyOrdering", sent_schema)

            fc_part = gen_out["candidates"][0]["content"]["parts"][0]["functionCall"]
            self.assertEqual(fc_part["name"], "read_clause")
            self.assertEqual(fc_part["args"], {"clause_id": "3"})

            # 4. Follow-up turn with ID-less Gemini `functionResponse` + SSE streaming (`?alt=sse`)
            followup_payload = {
                "contents": [
                    {"role": "user", "parts": [{"text": "Read clause 3"}]},
                    {"role": "model", "parts": [{"functionCall": {"name": "read_clause", "args": {"clause_id": "3"}}}]},
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": "read_clause",
                                    "response": {"text": "Liability cap is 12 months fees."},
                                }
                            }
                        ],
                    },
                ]
            }
            sse_req = urllib.request.Request(
                f"{gw_base}/v1beta/models/tokspur:streamGenerateContent?alt=sse",
                data=json.dumps(followup_payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _LOOPBACK_OPENER.open(sse_req, timeout=5) as resp:
                raw_sse = resp.read().decode("utf-8")

            # Verify assistant tool_call_id and tool role tool_call_id matched cleanly
            up_msgs = mock_tokspur.last_request_body["messages"]
            self.assertEqual(up_msgs[1]["tool_calls"][0]["id"], up_msgs[2]["tool_call_id"])

            events = [
                json.loads(line[5:].strip())
                for line in raw_sse.splitlines()
                if line.startswith("data:")
            ]
            combined_text = "".join(
                p.get("text", "")
                for ev in events
                for p in ev["candidates"][0]["content"]["parts"]
            )
            self.assertEqual(combined_text, "Hello from tokspur Metal!")
        finally:
            gateway.shutdown()
            gateway.server_close()
            mock_tokspur.close()
            os.environ.pop("TOKSPUR_API_KEY", None)

    def test_python_sdk_adapter_and_bearer_bridge(self) -> None:
        mock_tokspur = _MockTokspurOpenAIServer(expected_key="sdk-secret-token")
        bridge = LocalBearerAuthBridge(upstream_base_url=mock_tokspur.base_url, api_key="sdk-secret-token")
        bridged_url = bridge.start()
        try:
            # Unauthenticated request to bridged_url succeeds because bridge injects Bearer header
            with _LOOPBACK_OPENER.open(f"{bridged_url}/models", timeout=3) as resp:
                models = json.loads(resp.read().decode())
            self.assertEqual(models["data"][0]["id"], "tokspur")

            # Stub `google.antigravity.LocalOpenAIAgentConfig` (without api_key param) to verify dynamic adaptation
            fake_google = types.ModuleType("google")
            fake_ag = types.ModuleType("google.antigravity")

            class StubLocalOpenAIAgentConfig:
                def __init__(self, model: str, base_url: str) -> None:
                    self.model = model
                    self.base_url = base_url

            fake_ag.LocalOpenAIAgentConfig = StubLocalOpenAIAgentConfig  # type: ignore[attr-defined]
            prev_google = sys.modules.get("google")
            prev_ag = sys.modules.get("google.antigravity")
            sys.modules["google"] = fake_google
            sys.modules["google.antigravity"] = fake_ag
            try:
                cfg = tokspur_agent_config(
                    model="tokspur",
                    base_url=mock_tokspur.base_url,
                    api_key="sdk-secret-token",
                )
                self.assertEqual(cfg.model, "tokspur")
                self.assertNotEqual(cfg.base_url, mock_tokspur.base_url)
                with _LOOPBACK_OPENER.open(f"{cfg.base_url}/models", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
            finally:
                if prev_google is None:
                    sys.modules.pop("google", None)
                else:
                    sys.modules["google"] = prev_google
                if prev_ag is None:
                    sys.modules.pop("google.antigravity", None)
                else:
                    sys.modules["google.antigravity"] = prev_ag
        finally:
            bridge.close()
            mock_tokspur.close()

    def test_mcp_server_stdio_and_zero_egress_chat(self) -> None:
        mock_tokspur = _MockTokspurOpenAIServer(expected_key="mcp-secret-token")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            secret_doc = tmp / "nda.md"
            secret_doc.write_text(
                "# 1. Confidentiality\nReceiving Party shall keep Confidential Information strictly secret.\n\n"
                "# 2. Term\nThis Agreement remains in effect for three (3) years.\n",
                encoding="utf-8",
            )
            redacted_out = tmp / "review_out.md"

            env = dict(os.environ)
            env["TOKSPUR_API_KEY"] = "mcp-secret-token"
            env["TOKSPUR_AUTO_UPDATE"] = "0"

            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "bin" / "tokspur_ag_mcp.py"), "--data-dir", str(tmp / "data")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )

            def rpc(req_id: int, method: str, params: dict) -> dict:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        err = proc.stderr.read() if proc.stderr else ""
                        raise RuntimeError(f"MCP server EOF ({err})")
                    parsed = json.loads(line)
                    if parsed.get("id") == req_id:
                        return parsed

            try:
                init = rpc(
                    1,
                    "initialize",
                    {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1.0"},
                    },
                )
                caps = init["result"]["capabilities"]
                self.assertIn("tools", caps)
                self.assertIn("resources", caps)

                res_list = rpc(2, "resources/list", {})
                res_by_uri = {r["uri"]: r for r in res_list["result"]["resources"]}
                self.assertIn("ui://tokspur/app.html", res_by_uri)
                self.assertEqual(
                    res_by_uri["ui://tokspur/app.html"]["_meta"]["com.google.antigravity/ui"]["appOrigin"],
                    "agy-mcp-app",
                )

                ui_res = rpc(3, "resources/read", {"uri": "ui://tokspur/app.html"})
                ui_item = ui_res["result"]["contents"][0]
                self.assertEqual(ui_item["mimeType"], "text/html;profile=mcp-app")
                self.assertEqual(
                    ui_item["_meta"]["com.google.antigravity/ui"]["appOrigin"],
                    "agy-mcp-app",
                )
                self.assertTrue(ui_item["_meta"]["ui"]["permissions"]["clipboardWrite"])
                capital_brand = "Tok" + "spur"
                self.assertIn("<title>tokspur</title>", ui_item["text"])
                self.assertNotIn(f"{capital_brand} Studio", ui_item["text"])
                self.assertIsNone(re.search(rf"\b{capital_brand}\b", ui_item["text"]))
                self.assertNotIn("<!-- INLINE_BUNDLE -->", ui_item["text"])
                self.assertIn('role="tab"', ui_item["text"])
                self.assertIn('role="tabpanel"', ui_item["text"])
                self.assertIn('aria-live="polite"', ui_item["text"])
                # Verify full Antigravity host theme variable binding & no hardcoded dark-only surfaces
                for host_token in (
                    "--color-background-primary",
                    "--color-background-secondary",
                    "--color-background-tertiary",
                    "--color-background-inverse",
                    "--color-text-primary",
                    "--color-text-inverse",
                    "--color-border-primary",
                    "--color-ring-primary",
                    "--font-sans",
                    "--font-mono",
                ):
                    self.assertIn(host_token, ui_item["text"])

                # Verify full tool catalog including native `tokspur mcp` contract tools
                tools_list = rpc(30, "tools/list", {})["result"]["tools"]
                self.assertIsNone(re.search(rf"\b{capital_brand}\b", json.dumps(tools_list)))
                tools_by_name = {t["name"]: t for t in tools_list}
                tool_names = set(tools_by_name.keys())
                open_meta = tools_by_name["open_tokspur"]["_meta"]["com.google.antigravity/ui"]["entrypoints"]
                aux_ep = next(ep for ep in open_meta if ep["type"] == "aux_pane")
                self.assertTrue(aux_ep.get("hideFloatingComposer"))
                self.assertEqual(aux_ep.get("title"), "tokspur")
                for expected_tool in (
                    "open_tokspur",
                    "tokspur_status",
                    "tokspur_serve",
                    "tokspur_stop",
                    "tokspur_pull",
                    "tokspur_chat",
                    "tokspur_gateway",
                    "inspect_document",
                    "inspect_clause",
                    "search_corpus",
                    "review_status",
                    "export_docx",
                    "run_review",
                ):
                    self.assertIn(expected_tool, tool_names)

                # Verify `open_tokspur` with empty `{}` args (as launched by Side-Pane "+" or Left Sidebar)
                open_res = rpc(31, "tools/call", {"name": "open_tokspur", "arguments": {}})["result"]
                self.assertFalse(open_res.get("isError", False))
                self.assertTrue(open_res["structuredContent"]["state"]["installed"])

                # Verify live native signed-Rust `tokspur mcp` forwarding (`inspect_document`, `inspect_clause`, `search_corpus`)
                insp_doc = rpc(
                    32,
                    "tools/call",
                    {"name": "inspect_document", "arguments": {"path": str(secret_doc)}},
                )["result"]
                self.assertFalse(insp_doc.get("isError", False))
                self.assertGreaterEqual(insp_doc["structuredContent"]["clause_count"], 2)

                insp_clause = rpc(
                    33,
                    "tools/call",
                    {"name": "inspect_clause", "arguments": {"path": str(secret_doc), "clause_id": "1"}},
                )["result"]
                self.assertFalse(insp_clause.get("isError", False))
                self.assertIn("Confidential Information", insp_clause["content"][0]["text"])

                bm25_res = rpc(
                    34,
                    "tools/call",
                    {
                        "name": "search_corpus",
                        "arguments": {"corpus_path": str(secret_doc), "query": "three years"},
                    },
                )["result"]
                self.assertFalse(bm25_res.get("isError", False))


                # Zero-egress tokspur_chat with attach_files + cloud redaction
                chat_res = rpc(
                    4,
                    "tools/call",
                    {
                        "name": "tokspur_chat",
                        "arguments": {
                            "prompt": "Summarize obligations.",
                            "attach_files": [str(secret_doc)],
                            "port": mock_tokspur.port,
                            "save_output_to": str(redacted_out),
                            "redact_output_from_model": True,
                        },
                    },
                )["result"]
                self.assertFalse(chat_res.get("isError", False))
                self.assertTrue(redacted_out.is_file())
                self.assertIn("Processed locally:", redacted_out.read_text(encoding="utf-8"))
                # Model-visible content must NOT contain the confidential text when redacted
                visible_text = chat_res["content"][0]["text"]
                self.assertNotIn("Processed locally:", visible_text)
                self.assertEqual(chat_res["structuredContent"]["response"], "[REDACTED_FROM_CLOUD_CONTEXT]")
                self.assertNotIn("ui_response", chat_res["structuredContent"])

                # Verify attached file SHA-256 matched disk bytes
                expected_sha = hashlib.sha256(secret_doc.read_bytes()).hexdigest()
                self.assertEqual(
                    chat_res["structuredContent"]["attached_files"][0]["sha256"],
                    expected_sha,
                )

                # Verify `resolve_file_uri` safely encodes spaces and `#` in file:// URIs
                tricky_doc = tmp / "My NDA #2 (Draft).md"
                tricky_doc.write_text("# 1. Scope\nConfidential.\n", encoding="utf-8")
                uri_res = rpc(
                    35,
                    "tools/call",
                    {
                        "name": "app_control",
                        "arguments": {
                            "operation": "resolve_file_uri",
                            "params": {"path": str(tricky_doc)},
                        },
                    },
                )["result"]["structuredContent"]
                self.assertTrue(uri_res["ok"])
                self.assertTrue(uri_res["exists"])
                self.assertIn("%232", uri_res["uri"])
                self.assertIn("My%20NDA", uri_res["uri"])
            finally:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream:
                        try:
                            stream.close()
                        except OSError:
                            pass
                proc.terminate()
                proc.wait(timeout=5)
                mock_tokspur.close()

    def test_bugfix_regressions_bridge_reuse_sse_usage_chunked_and_confinement(self) -> None:
        # 1. Strict _pid_alive guards against booleans, PID 1, and unrelated process commands
        self.assertFalse(ag_mcp._pid_alive(True))
        self.assertFalse(ag_mcp._pid_alive(1))
        self.assertTrue(ag_mcp._pid_alive(os.getpid(), expect_substr="python"))
        self.assertFalse(ag_mcp._pid_alive(os.getpid(), expect_substr="definitely-not-this-process-xyz"))

        # 2. NativeTokspurMcpBridge reuses persistent `tokspur mcp` child PID across calls with explicit port
        tokspur_bin = ag_mcp.TokspurRuntime(ROOT, Path(tempfile.gettempdir())).find_tokspur_bin()
        if tokspur_bin:
            with tempfile.TemporaryDirectory() as tmpdir:
                doc = Path(tmpdir) / "clause.md"
                doc.write_text("# 1. Term\nOne year.\n", encoding="utf-8")
                bridge = ag_mcp.NativeTokspurMcpBridge(tokspur_bin, dict(os.environ))
                try:
                    r1 = bridge.call_tool("inspect_document", {"path": str(doc)}, port=18081)
                    self.assertFalse(r1.get("isError", False))
                    pid_first = bridge._proc.pid if bridge._proc else None
                    self.assertIsNotNone(pid_first)
                    r2 = bridge.call_tool("inspect_clause", {"path": str(doc), "clause_id": "1"}, port=18081)
                    self.assertFalse(r2.get("isError", False))
                    pid_second = bridge._proc.pid if bridge._proc else None
                    self.assertEqual(pid_first, pid_second)
                finally:
                    bridge.close()

        # 3. Gemini gateway SSE with separate trailing `include_usage` chunk emits finishReason ONCE with full usage
        class _TrailingUsageHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                chunks = [
                    {"choices": [{"delta": {"content": "Part A "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "Part B"}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": 44, "completion_tokens": 19, "total_tokens": 63}},
                ]
                raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                body = raw.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TrailingUsageHandler)
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()
        os.environ["TOKSPUR_API_KEY"] = "sse-test-key"
        gateway = gw.create_gateway_server(
            host="127.0.0.1",
            port=0,
            tokspur_url=f"http://127.0.0.1:{up_srv.server_address[1]}/v1",
        )
        threading.Thread(target=gateway.serve_forever, daemon=True).start()
        try:
            gw_port = gateway.server_address[1]
            # Send chunked HTTP POST to verify Transfer-Encoding: chunked body reader
            conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
            payload_bytes = json.dumps({"contents": [{"role": "user", "parts": {"text": "Hi"}}]}).encode("utf-8")
            conn.putrequest("POST", "/v1beta/models/tokspur:streamGenerateContent?alt=sse")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            conn.send(f"{len(payload_bytes):X}\r\n".encode("ascii") + payload_bytes + b"\r\n0\r\n\r\n")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            sse_text = resp.read().decode("utf-8")
            conn.close()

            events = [json.loads(ln[5:].strip()) for ln in sse_text.splitlines() if ln.startswith("data:")]
            finish_events = [e for e in events if e["candidates"][0].get("finishReason")]
            self.assertEqual(len(finish_events), 1, f"Expected exactly 1 finishReason event, got {events}")
            self.assertEqual(finish_events[0]["usageMetadata"]["totalTokenCount"], 63)
        finally:
            gateway.shutdown()
            gateway.server_close()
            up_srv.shutdown()
            up_srv.server_close()
            os.environ.pop("TOKSPUR_API_KEY", None)

        # 4. LocalBearerAuthBridge returns clean HTTP 503 JSON when upstream port is closed
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        bridge = LocalBearerAuthBridge(f"http://127.0.0.1:{closed_port}/v1", api_key="dead-port-key")
        b_url = bridge.start()
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx503:
                _LOOPBACK_OPENER.open(f"{b_url}/models", timeout=3)
            self.assertEqual(ctx503.exception.code, 503)
        finally:
            bridge.close()

        # 5. Streamable HTTP mode confines `save_output_to` strictly within `redacted-outputs/`
        mock_ts = _MockTokspurOpenAIServer(expected_key="confine-key")
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                escape_target = tmp / "outside_escape.txt"
                rt = ag_mcp.TokspurRuntime(
                    plugin_root=ROOT,
                    data_dir=tmp / "data",
                    transport_mode="streamable-http",
                    cloud_redaction=True,
                )
                try:
                    out = rt.local_chat(
                        prompt="Test confinement",
                        port=mock_ts.port,
                        save_output_to=str(escape_target),
                        api_key_override="confine-key",
                    )
                    self.assertTrue(out["ok"])
                    self.assertFalse(escape_target.exists())
                    saved = Path(out["saved_output_to"]).resolve()
                    self.assertIn(rt.redacted_dir.resolve(), saved.parents)
                finally:
                    rt.bridge.close()
        finally:
            mock_ts.close()

    def test_cloud_redaction_review_tools_file_uri_schema_and_launchers(self) -> None:
        # 1. Cloud redaction scrubs run_review, review_status, and inspect_document prose fields
        sample_review = {
            "content": [{"type": "text", "text": "raw fallback"}],
            "structuredContent": {
                "clause_id": "4",
                "finding": "Unlimited indemnity exposed in Clause 4.2",
                "proposed_text": "Cap indemnity at 2x annual fees.",
                "rationale": "Confidential M&A deal cap requirement.",
                "items": [{"heading": "Secret Project Nebula", "quote": "Party A transfers IP."}],
            },
        }
        for tool_name in ("run_review", "review_status", "inspect_document"):
            scrubbed = ag_mcp._redact_contract_result(tool_name, sample_review)
            dumped = json.dumps(scrubbed)
            self.assertNotIn("Unlimited indemnity", dumped)
            self.assertNotIn("Cap indemnity", dumped)
            self.assertNotIn("Project Nebula", dumped)
            self.assertNotIn("Party A transfers IP", dumped)
            self.assertTrue(scrubbed["structuredContent"]["cloud_redacted"])

        # 2. Cloud-redacted runtime scrubs log_tail in collect_state()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rt = ag_mcp.TokspurRuntime(ROOT, tmp / "data", transport_mode="streamable-http", cloud_redaction=True)
            try:
                (rt.logs_dir / "tokspur-serve.log").write_text("CONFIDENTIAL_LOG_PROMPT_SECRET\n", encoding="utf-8")
                state = rt.collect_state()
                if state.get("installed"):
                    self.assertNotIn("CONFIDENTIAL_LOG_PROMPT_SECRET", json.dumps(state))
            finally:
                rt.bridge.close()

        # 3. file:// URI with %20 spaces normalizes cleanly in _normalize_macos_path
        norm = ag_mcp._normalize_macos_path("file:///tmp/My%20Contract%20Draft.docx")
        self.assertEqual(norm, "/private/tmp/My Contract Draft.docx")

        # 4. Gemini schema normalizer recursively normalizes additionalProperties & $defs, and colon model route parses
        norm_schema = gw.normalize_gemini_schema(
            {
                "type": "OBJECT",
                "additionalProperties": {"type": "STRING", "nullable": True},
                "$defs": {"Item": {"type": "INTEGER"}},
            }
        )
        self.assertEqual(norm_schema["type"], "object")
        self.assertEqual(norm_schema["additionalProperties"]["type"], ["string", "null"])
        self.assertEqual(norm_schema["$defs"]["Item"]["type"], "integer")
        self.assertEqual(gw._parse_models_route("/v1beta/models/qwen4:35b:generateContent", is_post=True), ("qwen4:35b", "generateContent"))
        self.assertEqual(gw._parse_models_route("/v1beta/models/qwen4:35b", is_post=False), ("qwen4:35b", None))

        # 5. Spurious empty user turn is not appended after functionResponse with empty text part
        translated = gw.gemini_to_openai_request(
            {
                "contents": [
                    {"role": "user", "parts": {"text": "Check clause 1"}},
                    {"role": "model", "parts": [{"functionCall": {"name": "read_clause", "args": {"id": "1"}}}]},
                    {
                        "role": "user",
                        "parts": [
                            {"functionResponse": {"name": "read_clause", "response": {"output": "ok"}}},
                            {"text": ""},
                        ],
                    },
                ]
            }
        )
        self.assertEqual([m["role"] for m in translated["messages"]], ["user", "assistant", "tool"])

        # 6. CLI launchers all support --check and exit 0 with valid JSON
        for launcher in ("tokspur-agy", "tokspur-claude", "tokspur-codex"):
            res = subprocess.run(
                [sys.executable, str(ROOT / "bin" / launcher), "--check"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{launcher} --check failed: {res.stderr}")
            parsed = json.loads(res.stdout)
            self.assertIsInstance(parsed, dict)

        # 7. Gemini gateway merges consecutive user turns across thought-only model turns & blocks Host DNS rebinding
        merged_turns = gw.gemini_to_openai_request(
            {
                "contents": [
                    {"role": "user", "parts": [{"text": "First user prompt"}]},
                    {"role": "model", "parts": [{"text": "internal thought only", "thought": True}]},
                    {"role": "user", "parts": [{"text": "Second user prompt"}]},
                ]
            }
        )
        self.assertEqual(len(merged_turns["messages"]), 1)
        self.assertEqual(merged_turns["messages"][0]["role"], "user")
        self.assertIn("First user prompt", merged_turns["messages"][0]["content"])
        self.assertIn("Second user prompt", merged_turns["messages"][0]["content"])

        reb_gw = gw.create_gateway_server(host="127.0.0.1", port=0, tokspur_url="http://127.0.0.1:18081/v1")
        threading.Thread(target=reb_gw.serve_forever, daemon=True).start()
        try:
            reb_req = urllib.request.Request(
                f"http://127.0.0.1:{reb_gw.server_address[1]}/v1beta/models",
                headers={"Host": "evil.rebind.invalid"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_reb_gw:
                _LOOPBACK_OPENER.open(reb_req, timeout=3)
            self.assertEqual(ctx_reb_gw.exception.code, 403)
        finally:
            reb_gw.shutdown()
            reb_gw.server_close()

        # 8. LocalBearerAuthBridge blocks non-loopback Host DNS-rebinding attempts
        reb_bridge = LocalBearerAuthBridge("http://127.0.0.1:18081/v1", api_key="rebind-test-key")
        reb_b_url = reb_bridge.start()
        try:
            reb_b_req = urllib.request.Request(f"{reb_b_url}/models", headers={"Host": "evil.rebind.invalid"})
            with self.assertRaises(urllib.error.HTTPError) as ctx_reb_b:
                _LOOPBACK_OPENER.open(reb_b_req, timeout=3)
            self.assertEqual(ctx_reb_b.exception.code, 403)
        finally:
            reb_bridge.close()

        # 9. Host hardware detector reports real macOS Apple Silicon SoC & GPU cores (never policy-template M5 Max on M1 Max)
        if sys.platform == "darwin":
            host_hw = ag_mcp._detect_host_hardware()
            sysctl_chip = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if sysctl_chip:
                self.assertEqual(host_hw.get("chip"), sysctl_chip)
            self.assertGreater(int(host_hw.get("unified_memory_gib") or 0), 0)
            self.assertGreater(int(host_hw.get("gpu_cores") or 0), 0)


if __name__ == "__main__":
    unittest.main()
