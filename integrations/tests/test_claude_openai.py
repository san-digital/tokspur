from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import tomllib
import unittest
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bin"))
sys.path.insert(0, str(ROOT / "scripts"))

import install_hosts  # noqa: E402
import tokspur_ag_mcp as mcp_mod  # noqa: E402
from sdk.tokspur_openai import tokspur_openai_client  # noqa: E402

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _MockMultiProtocolTokspurServer:
    """Mock `tokspur-server` supporting OpenAI `/v1/chat/completions`, `/v1/responses`,
    and Anthropic `/v1/messages` with strict Bearer auth & anti-Origin checks.
    """

    def __init__(self, expected_key: str = "multi-secret-key") -> None:
        self.expected_key = expected_key
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _auth_ok(self) -> bool:
                if self.headers.get("Origin"):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return False
                auth = self.headers.get("Authorization", "")
                x_api = self.headers.get("x-api-key", "")
                if auth == f"Bearer {outer.expected_key}" or x_api == outer.expected_key:
                    return True
                self.send_response(401)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
                return False

            def _json(self, code: int, data: dict) -> None:
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if not self._auth_ok():
                    return
                if self.path == "/v1/models":
                    self._json(200, {"object": "list", "data": [{"id": "tokspur", "object": "model"}]})
                    return
                self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._auth_ok():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/v1/chat/completions":
                    text = payload.get("messages", [{}])[-1].get("content", "")
                    self._json(
                        200,
                        {
                            "id": "chatcmpl-local",
                            "object": "chat.completion",
                            "model": "tokspur",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": f"SECRET_CLAUSE_ANALYSIS: {text[:80]}"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 14, "completion_tokens": 8, "total_tokens": 22},
                        },
                    )
                    return

                if self.path == "/v1/responses":
                    inp = payload.get("input", "")
                    inp_text = inp if isinstance(inp, str) else json.dumps(inp)
                    self._json(
                        200,
                        {
                            "id": "resp_tokspur_1",
                            "object": "response",
                            "created_at": 1767000000,
                            "status": "completed",
                            "model": "tokspur",
                            "output": [
                                {
                                    "id": "msg_tokspur_1",
                                    "type": "message",
                                    "status": "completed",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": f"Responses Metal OK: {inp_text[:60]}",
                                            "annotations": [],
                                        }
                                    ],
                                }
                            ],
                            "usage": {
                                "input_tokens": 10,
                                "input_tokens_details": {"cached_tokens": 0},
                                "output_tokens": 6,
                                "output_tokens_details": {"reasoning_tokens": 0},
                                "total_tokens": 16,
                            },
                        },
                    )
                    return

                if self.path == "/v1/messages":
                    user_msg = payload.get("messages", [{}])[-1].get("content", "")
                    self._json(
                        200,
                        {
                            "id": "msg_anthropic_local",
                            "type": "message",
                            "role": "assistant",
                            "model": "tokspur",
                            "content": [{"type": "text", "text": f"Anthropic Metal OK: {user_msg}"}],
                            "stop_reason": "end_turn",
                            "stop_sequence": None,
                            "usage": {"input_tokens": 11, "output_tokens": 7},
                        },
                    )
                    return

                if self.path == "/v1/messages/count_tokens":
                    self._json(200, {"input_tokens": 42})
                    return

                self._json(404, {"error": f"unknown route {self.path}"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class ClaudeAndOpenAIIntegrationTests(unittest.TestCase):
    def test_mcpb_bundle_and_claude_code_manifests(self) -> None:
        claude_manifest = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(claude_manifest["name"], "tokspur")
        mcp_json = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))
        self.assertIn("tokspur", mcp_json["mcpServers"])

        mcpb_file = ROOT / "dist" / "tokspur.mcpb"
        self.assertTrue(mcpb_file.is_file())
        with zipfile.ZipFile(mcpb_file, "r") as zf:
            names = set(zf.namelist())
            self.assertTrue({"manifest.json", "icon.png", "bin/tokspur_ag_mcp.py", "ui/dist/app.html"}.issubset(names))
            m = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(m["manifest_version"], "0.3")
            self.assertTrue(zf.read("icon.png").startswith(b"\x89PNG\r\n\x1a\n"))
            app_info = zf.getinfo("ui/dist/app.html")
            self.assertEqual(app_info.compress_type, zipfile.ZIP_DEFLATED)
            self.assertLess(app_info.compress_size, app_info.file_size)

    def test_installer_claude_desktop_and_codex_toml_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mcp_script = ROOT / "bin" / "tokspur_ag_mcp.py"

            # 1. Claude Desktop non-destructive JSON merge
            cd_cfg = tmp / "claude_desktop_config.json"
            cd_cfg.write_text(
                json.dumps(
                    {
                        "coworkUserFilesPath": "/Users/test/Cowork",
                        "preferences": {"theme": "dark"},
                        "mcpServers": {"existing": {"command": "node", "args": ["srv.js"]}},
                    }
                ),
                encoding="utf-8",
            )
            install_hosts.install_claude_desktop(mcp_script, home=tmp, config_override=cd_cfg)
            merged_cd = json.loads(cd_cfg.read_text(encoding="utf-8"))
            self.assertEqual(merged_cd["coworkUserFilesPath"], "/Users/test/Cowork")
            self.assertIn("existing", merged_cd["mcpServers"])
            self.assertIn("tokspur", merged_cd["mcpServers"])
            self.assertTrue((tmp / "claude_desktop_config.json.tokspur.bak").is_file())

            # 2. Codex TOML idempotent merge
            sample_toml = (
                '[features]\nfast_mode = true\n\n'
                '[mcp_servers.existing_srv]\ncommand = "echo"\nargs = ["hi"]\n'
            )
            once = install_hosts.merge_codex_toml_text(sample_toml, mcp_script=mcp_script)
            twice = install_hosts.merge_codex_toml_text(once, mcp_script=mcp_script)
            self.assertEqual(once, twice)
            parsed = tomllib.loads(twice)
            self.assertTrue(parsed["features"]["fast_mode"])
            self.assertIn("existing_srv", parsed["mcp_servers"])
            self.assertEqual(parsed["model_providers"]["tokspur-local"]["wire_api"], "responses")
            self.assertEqual(parsed["profiles"]["tokspur"]["model"], "tokspur")

    def test_streamable_http_mcp_auth_csrf_sessions_and_cloud_redaction(self) -> None:
        mock_ts = _MockMultiProtocolTokspurServer(expected_key="http-mcp-upstream-key")
        os.environ["TOKSPUR_API_KEY"] = "http-mcp-upstream-key"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            nda = tmp / "confidential_nda.md"
            nda.write_text(
                "# 1. Non-Disclosure\nParty B must never disclose Project Aurora source code.\n\n"
                "# 2. Governing Law\nLaws of England and Wales apply.\n",
                encoding="utf-8",
            )

            runtime = mcp_mod.TokspurRuntime(
                plugin_root=ROOT,
                data_dir=tmp / "data",
                transport_mode="streamable-http",
                cloud_redaction=True,
            )
            connector_token = runtime.ensure_connector_token()
            mcp_srv = mcp_mod.TokspurAntigravityMcpServer(runtime=runtime)
            httpd = mcp_mod.create_streamable_http_mcp_server(
                mcp_srv,
                host="127.0.0.1",
                port=0,
                bearer_token=connector_token,
                allow_tunnel_hosts=True,
            )
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            port = httpd.server_address[1]
            url = f"http://127.0.0.1:{port}/mcp"

            try:
                # 1. Missing Bearer token -> 401
                req_unauth = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx401:
                    _LOOPBACK_OPENER.open(req_unauth, timeout=3)
                self.assertEqual(ctx401.exception.code, 401)

                # 2. Browser Origin header -> 403
                req_origin = urllib.request.Request(
                    url,
                    data=b"{}",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Origin": "https://evil.example",
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx403:
                    _LOOPBACK_OPENER.open(req_origin, timeout=3)
                self.assertEqual(ctx403.exception.code, 403)

                # 3. Evil DNS-rebinding Host header -> 403, whereas trycloudflare tunnel Host -> 200
                req_bad_host = urllib.request.Request(
                    url,
                    data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Host": "attacker.invalid",
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_host:
                    _LOOPBACK_OPENER.open(req_bad_host, timeout=3)
                self.assertEqual(ctx_host.exception.code, 403)

                # 3b. IPv6 loopback Host header `[::1]:port` is allowed and empty JSON-RPC batch `[]` returns 400 (-32600)
                ipv6_ping = urllib.request.Request(
                    url,
                    data=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Host": f"[::1]:{port}",
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(ipv6_ping, timeout=3) as resp_v6:
                    self.assertEqual(resp_v6.status, 200)

                empty_batch_req = urllib.request.Request(
                    url,
                    data=b"[]",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_empty:
                    _LOOPBACK_OPENER.open(empty_batch_req, timeout=3)
                self.assertEqual(ctx_empty.exception.code, 400)
                err_json = json.loads(ctx_empty.exception.read().decode())
                self.assertEqual(err_json["error"]["code"], -32600)

                # 4. Initialize via valid Cloudflare tunnel Host header + receive Mcp-Session-Id
                init_req = urllib.request.Request(
                    url,
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
                        }
                    ).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Host": "demo-tunnel.trycloudflare.com",
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(init_req, timeout=5) as resp:
                    sid = resp.headers.get("Mcp-Session-Id")
                    init_body = json.loads(resp.read().decode())
                self.assertTrue(sid)
                self.assertEqual(init_body["result"]["protocolVersion"], "2025-03-26")

                # 5. Notification returns 202 Accepted
                notif_req = urllib.request.Request(
                    url,
                    data=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Mcp-Session-Id": sid,
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(notif_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 202)

                # 6. tools/list includes cross-host OpenAI Apps SDK + SEP-1865 metadata
                tl_req = urllib.request.Request(
                    url,
                    data=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Mcp-Session-Id": sid,
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(tl_req, timeout=5) as resp:
                    tools = json.loads(resp.read().decode())["result"]["tools"]
                open_tool = next(t for t in tools if t["name"] == "open_tokspur")
                self.assertEqual(open_tool["_meta"]["ui"]["resourceUri"], "ui://tokspur/app.html")
                self.assertEqual(open_tool["_meta"]["openai/outputTemplate"], "ui://tokspur/app.html")

                # 7. Cloud Redaction enforced on `tokspur_chat` and `inspect_clause`
                chat_req = urllib.request.Request(
                    url,
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "tokspur_chat",
                                "arguments": {
                                    "prompt": "Analyze NDA",
                                    "attach_files": [str(nda)],
                                    "port": mock_ts.port,
                                },
                            },
                        }
                    ).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Mcp-Session-Id": sid,
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(chat_req, timeout=5) as resp:
                    chat_out = json.loads(resp.read().decode())["result"]
                self.assertNotIn("SECRET_CLAUSE_ANALYSIS", json.dumps(chat_out))
                saved_file = Path(chat_out["structuredContent"]["saved_output_to"])
                self.assertTrue(saved_file.is_file())
                self.assertIn("SECRET_CLAUSE_ANALYSIS", saved_file.read_text(encoding="utf-8"))

                clause_req = urllib.request.Request(
                    url,
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "inspect_clause",
                                "arguments": {"path": str(nda), "clause_id": "1"},
                            },
                        }
                    ).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {connector_token}",
                        "Mcp-Session-Id": sid,
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(clause_req, timeout=5) as resp:
                    clause_out = json.loads(resp.read().decode())["result"]
                self.assertNotIn("Project Aurora", json.dumps(clause_out))
                self.assertTrue(clause_out["structuredContent"]["cloud_redacted"])

                # 8. DELETE /mcp terminates session -> subsequent POST returns 404
                del_req = urllib.request.Request(
                    url,
                    headers={"Authorization": f"Bearer {connector_token}", "Mcp-Session-Id": sid},
                    method="DELETE",
                )
                with _LOOPBACK_OPENER.open(del_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 204)

                with self.assertRaises(urllib.error.HTTPError) as ctx404:
                    _LOOPBACK_OPENER.open(tl_req, timeout=3)
                self.assertEqual(ctx404.exception.code, 404)
            finally:
                httpd.shutdown()
                httpd.server_close()
                runtime.bridge.close()
                mock_ts.close()
                os.environ.pop("TOKSPUR_API_KEY", None)

    def test_openai_sdk_chat_and_responses_adapter(self) -> None:
        mock_ts = _MockMultiProtocolTokspurServer(expected_key="openai-sdk-secret")
        prev_openai = sys.modules.get("openai")
        injected_stub = False
        try:
            try:
                import openai as _real_openai  # noqa: F401
            except ImportError:
                with self.assertRaises(ImportError):
                    tokspur_openai_client(port=mock_ts.port, api_key="openai-sdk-secret")

                import types

                stub_openai = types.ModuleType("openai")

                class _StubOpenAI:
                    def __init__(self, *, base_url: str, api_key: str, **_: object) -> None:
                        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

                        def _post(path: str, payload: dict) -> dict:
                            req = urllib.request.Request(
                                f"{base_url}{path}",
                                data=json.dumps(payload).encode("utf-8"),
                                headers={
                                    "Content-Type": "application/json",
                                    "Authorization": f"Bearer {api_key}",
                                },
                            )
                            with opener.open(req, timeout=5) as resp:
                                return json.loads(resp.read().decode("utf-8"))

                        class _Completions:
                            def create(self, **kw: object) -> object:
                                body = _post("/chat/completions", dict(kw))
                                msg = types.SimpleNamespace(content=body["choices"][0]["message"]["content"])
                                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

                        class _Responses:
                            def create(self, **kw: object) -> object:
                                body = _post("/responses", dict(kw))
                                text = body["output"][0]["content"][0]["text"]
                                return types.SimpleNamespace(output_text=text)

                        self.chat = types.SimpleNamespace(completions=_Completions())
                        self.responses = _Responses()

                stub_openai.OpenAI = _StubOpenAI  # type: ignore[attr-defined]
                sys.modules["openai"] = stub_openai
                injected_stub = True

            client = tokspur_openai_client(port=mock_ts.port, api_key="openai-sdk-secret")
            chat_res = client.chat.completions.create(
                model="tokspur",
                messages=[{"role": "user", "content": "Hello OpenAI Chat"}],
            )
            self.assertIn("SECRET_CLAUSE_ANALYSIS", chat_res.choices[0].message.content)

            if hasattr(client, "responses"):
                resp_res = client.responses.create(model="tokspur", input="Hello OpenAI Responses")
                self.assertIn("Responses Metal OK", resp_res.output_text)
        finally:
            if injected_stub:
                if prev_openai is None:
                    sys.modules.pop("openai", None)
                else:
                    sys.modules["openai"] = prev_openai
            mock_ts.close()


    def test_inplace_installer_safety_guard(self) -> None:
        """Running install_antigravity_and_core_bundle when source == target must never delete source files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_plugins_root = tmp / "plugins"
            fake_repo = fake_plugins_root / "tokspur"
            (fake_repo / "bin").mkdir(parents=True)
            (fake_repo / "ui" / "dist").mkdir(parents=True)
            (fake_repo / "plugin.json").write_text('{"name":"tokspur"}', encoding="utf-8")
            (fake_repo / "bin" / "tokspur_ag_mcp.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            (fake_repo / "ui" / "dist" / "app.html").write_text("<!doctype html>", encoding="utf-8")

            prev_env = os.environ.get("ANTIGRAVITY_PLUGINS_DIR")
            os.environ["ANTIGRAVITY_PLUGINS_DIR"] = str(fake_plugins_root)
            try:
                out_dir = install_hosts.install_antigravity_and_core_bundle(fake_repo, home=tmp / "home")
                self.assertEqual(out_dir.resolve(), fake_repo.resolve())
                self.assertTrue((fake_repo / "bin" / "tokspur_ag_mcp.py").is_file())
                self.assertTrue((fake_repo / "ui" / "dist" / "app.html").is_file())
            finally:
                if prev_env is None:
                    os.environ.pop("ANTIGRAVITY_PLUGINS_DIR", None)
                else:
                    os.environ["ANTIGRAVITY_PLUGINS_DIR"] = prev_env

    def test_streamable_http_ipv6_host_guards_export_redaction_and_file_guards(self) -> None:
        # 1. Verify export_docx and arbitrary contract tools also redact prose in cloud-redaction mode
        redacted_exp = mcp_mod._redact_contract_result(
            "export_docx",
            {"content": [{"type": "text", "text": "Raw confidential export summary text"}]},
        )
        self.assertTrue(redacted_exp["structuredContent"]["cloud_redacted"])
        self.assertNotIn("Raw confidential export summary", json.dumps(redacted_exp))

        # 2. Verify IPv6 `[::1]:port` Host acceptance and empty / malformed / bare-suffix Host rejection
        mock_ts = _MockMultiProtocolTokspurServer(expected_key="ipv6-guard-key")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rt_http = mcp_mod.TokspurRuntime(
                plugin_root=ROOT,
                data_dir=tmp / "data_http",
                transport_mode="streamable-http",
                cloud_redaction=True,
            )
            tok = rt_http.ensure_connector_token()
            srv = mcp_mod.TokspurAntigravityMcpServer(runtime=rt_http)
            httpd = mcp_mod.create_streamable_http_mcp_server(
                srv,
                host="127.0.0.1",
                port=0,
                bearer_token=tok,
                allow_tunnel_hosts=True,
            )
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            h_port = httpd.server_address[1]
            url = f"http://127.0.0.1:{h_port}/mcp"
            ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")

            try:
                # Valid bracketed IPv6 loopback Host -> 200
                ipv6_req = urllib.request.Request(
                    url,
                    data=ping_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {tok}",
                        "Host": f"[::1]:{h_port}",
                    },
                    method="POST",
                )
                with _LOOPBACK_OPENER.open(ipv6_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)

                # Malformed IPv6 suffix, empty Host, and bare `.trycloudflare.com` (no subdomain) -> 403
                for bad_host in (f"[::1]evil.com:{h_port}", "", ".trycloudflare.com"):
                    bad_req = urllib.request.Request(
                        url,
                        data=ping_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {tok}",
                            "Host": bad_host,
                        },
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                        _LOOPBACK_OPENER.open(bad_req, timeout=3)
                    self.assertEqual(ctx_bad.exception.code, 403, f"Expected 403 for Host={bad_host!r}")

                # 3. Protected credential files (`chatgpt-connector-token` and `state/api-key`) cannot be attached
                blocked_tok = rt_http.local_chat(
                    prompt="Read token",
                    attach_files=[str(rt_http.connector_token_file)],
                    port=mock_ts.port,
                    api_key_override="ipv6-guard-key",
                )
                self.assertFalse(blocked_tok["ok"])
                self.assertIn("protected credential file", blocked_tok["error"])

                fake_state_dir = tmp / ".tokspur-qwen4-35b" / "state"
                fake_state_dir.mkdir(parents=True)
                fake_api_key = fake_state_dir / "api-key"
                fake_api_key.write_text("secret", encoding="utf-8")
                blocked_key = rt_http.local_chat(
                    prompt="Read api-key",
                    attach_files=[str(fake_api_key)],
                    port=mock_ts.port,
                    api_key_override="ipv6-guard-key",
                )
                self.assertFalse(blocked_key["ok"])
                self.assertIn("protected credential file", blocked_key["error"])

                # 4. Local stdio mode refuses overwriting symlinks via `save_output_to`
                rt_stdio = mcp_mod.TokspurRuntime(
                    plugin_root=ROOT,
                    data_dir=tmp / "data_stdio",
                    transport_mode="stdio",
                    cloud_redaction=False,
                )
                try:
                    real_target = tmp / "real_target.txt"
                    real_target.write_text("keep-me", encoding="utf-8")
                    sym_target = tmp / "sym_target.txt"
                    sym_target.symlink_to(real_target)
                    sym_res = rt_stdio.local_chat(
                        prompt="Try symlink write",
                        port=mock_ts.port,
                        save_output_to=str(sym_target),
                        api_key_override="ipv6-guard-key",
                    )
                    self.assertFalse(sym_res["ok"])
                    self.assertEqual(real_target.read_text(encoding="utf-8"), "keep-me")
                finally:
                    rt_stdio.bridge.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                rt_http.bridge.close()
                mock_ts.close()


if __name__ == "__main__":
    unittest.main()
