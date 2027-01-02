import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bin"))

import tokspur_ag_mcp as ag_mcp  # noqa: E402


class _MockStreamingProfileServer:
    """Loopback SSE mock simulating prefill delay, speculative bursts, reasoning deltas, and Tier 2 timings."""

    def __init__(
        self,
        expected_key: str = "prof-secret",
        include_server_timings: bool = False,
        telemetry_jsonl: Path | None = None,
    ) -> None:
        self.expected_key = expected_key
        self.include_server_timings = include_server_timings
        self.telemetry_jsonl = telemetry_jsonl
        self.request_count = 0
        self.seen_prefixes: set[str] = set()

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _auth_ok(self) -> bool:
                if self.headers.get("Origin"):
                    self.send_response(403)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return False
                if self.headers.get("Authorization") != f"Bearer {outer.expected_key}":
                    self.send_response(401)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return False
                return True

            def do_GET(self):
                if not self._auth_ok():
                    return
                if self.path == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": "tokspur"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                if not self._auth_ok():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.request_count += 1

                user_msg = str((payload.get("messages") or [{}])[-1].get("content") or "")
                prefix_key = user_msg[:180]
                is_warm = prefix_key in outer.seen_prefixes
                outer.seen_prefixes.add(prefix_key)

                # Simulate faster TTFT on warm shared-prefix hit
                time.sleep(0.006 if is_warm else 0.025)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                bursts = [
                    {"choices": [{"delta": {"reasoning_content": "plan step 1 "}}]},
                    {"choices": [{"delta": {"content": "class RingBuffer "}}]},
                    {"choices": [{"delta": {"content": "{ push(item) {} "}}]},
                    {"choices": [{"delta": {"content": "shift() { return null; } "}}]},
                    {"choices": [{"delta": {"content": "toArray() { return []; } }"}, "finish_reason": "stop"}]},
                ]

                for idx, chunk in enumerate(bursts):
                    if idx > 0:
                        time.sleep(0.005)
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                final_chunk: dict = {
                    "id": f"cmpl-{outer.request_count}",
                    "model": "tokspur",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 512,
                        "completion_tokens": 40,
                        "total_tokens": 552,
                        "prompt_tokens_details": {"cached_tokens": 480 if is_warm else 0},
                        "completion_tokens_details": {"reasoning_tokens": 8},
                    },
                }
                if outer.include_server_timings:
                    final_chunk["timings"] = {
                        "cache_n": 480 if is_warm else 0,
                        "prompt_n": 32 if is_warm else 512,
                        "prompt_ms": 6.2 if is_warm else 48.0,
                        "prompt_per_second": 5161.29 if is_warm else 10666.67,
                        "predicted_n": 40,
                        "predicted_ms": 200.0,
                        "predicted_per_second": 200.0,
                    }
                    final_chunk["x_tokspur"] = {
                        "queue_ms": 0.3,
                        "reasoning_tokens": 8,
                        "content_tokens": 32,
                        "drafter": "dflash2",
                        "speculative": {
                            "draft_proposed_n": 48,
                            "draft_accepted_n": 36,
                            "verify_steps": 12,
                            "acceptance_rate": 0.75,
                            "tokens_per_verify_step": 3.33,
                        },
                        "metal": {
                            "counter_source": "MTLCounterSampleBuffer",
                            "gpu_prefill_ms": 46.4,
                            "gpu_draft_ms": 28.0,
                            "gpu_verify_ms": 168.0,
                            "allocated_bytes": 23622320128,
                            "kv_used_bytes": 268435456,
                        },
                    }

                if outer.telemetry_jsonl is not None:
                    outer.telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    rec = {
                        "ts": "2027-01-01T00:00:00Z",
                        "timings": final_chunk.get(
                            "timings",
                            {
                                "cache_n": 480 if is_warm else 0,
                                "prompt_n": 32 if is_warm else 512,
                                "prompt_ms": 6.0 if is_warm else 32.0,
                                "prompt_per_second": 5333.3,
                                "predicted_n": 40,
                                "predicted_ms": 205.0,
                                "predicted_per_second": 195.12,
                            },
                        ),
                    }
                    with outer.telemetry_jsonl.open("a", encoding="utf-8") as tfh:
                        tfh.write(json.dumps(rec) + "\n")

                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class NativeProfilerTests(unittest.TestCase):
    def test_hardware_sampler_never_crashes_in_sandbox_and_roofline_models_moe(self) -> None:
        sampler = ag_mcp.MacHardwareSampler(use_powermetrics=False)
        sampler.begin()
        time.sleep(0.01)
        hw = sampler.end(completion_tokens=64)
        self.assertIn(hw["provenance"], ("measured", "unavailable"))
        self.assertIn(hw["thermal_state"], ("nominal", "fair", "serious", "critical", "unknown"))
        self.assertIn(hw["vm_pressure"], ("normal", "warn", "critical", "unknown"))

        roof = ag_mcp._compute_moe_roofline(
            model_profile="qwen4",
            drafter="dflash2",
            chip="Apple M5 Max",
            gpu_cores=40,
            unified_memory_gib=64,
            kv_format="q8_0",
            prompt_tokens=2048,
            completion_tokens=256,
            decode_tok_per_s=194.26,
            tokens_per_verify_step=3.2,
        )
        self.assertEqual(roof["provenance"], "modeled")
        self.assertEqual(roof["soc_peak_bw_gbps"], 614.0)
        self.assertGreater(roof["single_token_equiv_bw_gbps"], roof["physical_bw_gbps_est"])
        self.assertGreater(roof["bandwidth_utilization_pct"], 10.0)
        self.assertLessEqual(roof["bandwidth_utilization_pct"], 100.0)

    def test_sse_measured_profile_baselines_and_warm_prefix_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sr = tmp / "state_root"
            api_key_file = sr / ".tokspur-qwen4-35b" / "state" / "api-key"
            api_key_file.parent.mkdir(parents=True, exist_ok=True)
            api_key_file.write_text("prof-secret\n", encoding="utf-8")

            mock_srv = _MockStreamingProfileServer(expected_key="prof-secret", include_server_timings=False)
            try:
                rt = ag_mcp.TokspurRuntime(plugin_root=ROOT, data_dir=tmp / "data")
                rt.save_settings({"port": mock_srv.port, "state_root": str(sr), "model": "qwen4", "drafter": "dflash2"})

                res = rt.run_profile(action="run", preset="quick", save_baseline="base-v1")
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["metrics"]["prefill_provenance"], "measured")
                self.assertEqual(res["metrics"]["decode_provenance"], "measured")
                self.assertGreater(res["metrics"]["ttft_ms"], 5.0)
                self.assertGreater(res["metrics"]["decode_tok_per_s"], 10.0)
                self.assertEqual(res["tokens"]["reasoning_tokens"], 8)
                self.assertEqual(res["tokens"]["content_tokens"], 32)
                self.assertEqual(res["itl_ms"]["sample_count"], 4)
                self.assertIsNotNone(res["itl_ms"]["p50"])
                self.assertIsNotNone(res["itl_ms"]["p95"])
                self.assertEqual(res["saved_baseline"], "base-v1")

                b_file = tmp / "data" / "profiles" / "base-v1.json"
                self.assertTrue(b_file.is_file())
                self.assertEqual(b_file.stat().st_mode & 0o777, 0o600)

                # Reject path traversal in baseline names
                bad = rt.run_profile(action="run", preset="quick", save_baseline="../escape")
                self.assertFalse(bad["ok"])

                # Compare against saved baseline
                cmp_res = rt.run_profile(action="run", preset="quick", compare_baseline="base-v1")
                self.assertTrue(cmp_res["ok"])
                self.assertEqual(cmp_res["baseline_diff"]["baseline_name"], "base-v1")
                self.assertIn(cmp_res["baseline_diff"]["verdict"], ("within_noise", "improved", "regressed"))

                # Warm shared-prefix 2-pass probe measures speedup
                warm_res = rt.run_profile(action="run", preset="warm-prefix")
                self.assertTrue(warm_res["ok"])
                self.assertIn("prefix_cache_probe", warm_res)
                self.assertGreater(warm_res["prefix_cache_probe"]["ttft_speedup_x"], 1.1)
            finally:
                mock_srv.close()

    def test_tier2_server_verified_timings_telemetry_jsonl_and_mcp_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sr = tmp / "state_root"
            tel_file = sr / ".tokspur-qwen4-35b" / "state" / "telemetry.jsonl"
            key_file = sr / ".tokspur-qwen4-35b" / "state" / "api-key"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            key_file.write_text("tier2-key\n", encoding="utf-8")

            mock_srv = _MockStreamingProfileServer(
                expected_key="tier2-key",
                include_server_timings=True,
                telemetry_jsonl=tel_file,
            )
            try:
                rt = ag_mcp.TokspurRuntime(
                    plugin_root=ROOT,
                    data_dir=tmp / "data",
                    transport_mode="streamable-http",
                    cloud_redaction=True,
                )
                rt.save_settings({"port": mock_srv.port, "state_root": str(sr), "model": "qwen4", "drafter": "dflash2"})
                mcp = ag_mcp.TokspurAntigravityMcpServer(runtime=rt)

                # Public MCP tool `tokspur_profile`
                rpc_res = mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 101,
                        "method": "tools/call",
                        "params": {
                            "name": "tokspur_profile",
                            "arguments": {"action": "abba", "preset": "code-decode", "compare_preset": "prose-decode"},
                        },
                    }
                )
                assert rpc_res is not None
                result = rpc_res["result"]
                self.assertFalse(result.get("isError", False), result)
                sc = result["structuredContent"]
                self.assertEqual(sc["metrics"]["decode_provenance"], "server_verified")
                self.assertEqual(sc["metrics"]["decode_tok_per_s"], 200.0)
                self.assertEqual(sc["speculative"]["provenance"], "server_verified")
                self.assertEqual(sc["speculative"]["acceptance_rate"], 0.75)
                self.assertEqual(sc["metal"]["counter_source"], "MTLCounterSampleBuffer")
                self.assertTrue(sc["telemetry_log_correlated"])
                self.assertEqual(sc["abba_comparison"]["schedule"], ["A", "B", "B", "A"])

                # Read state/telemetry.jsonl with cloud_redaction path protection
                tel_rpc = mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 102,
                        "method": "tools/call",
                        "params": {"name": "app_profile", "arguments": {"action": "telemetry"}},
                    }
                )
                assert tel_rpc is not None
                tel_sc = tel_rpc["result"]["structuredContent"]
                self.assertTrue(tel_sc["available"])
                self.assertEqual(tel_sc["path"], "[REDACTED_IN_CLOUD_MODE]")
                self.assertEqual(tel_sc["record_count"], 4)
                self.assertEqual(tel_sc["summary"]["decode_tok_per_s_p50"], 200.0)

                # CLI `tokspur-profile --check` and `--json`
                chk = subprocess.run(
                    [sys.executable, str(ROOT / "bin" / "tokspur-profile"), "--check", "--port", str(mock_srv.port)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(chk.returncode, 0, chk.stderr)
                self.assertTrue(json.loads(chk.stdout)["ok"])

                cli_env = dict(os.environ)
                cli_env["TOKSPUR_API_KEY"] = "tier2-key"
                cli_run = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "bin" / "tokspur-profile"),
                        "--preset",
                        "quick",
                        "--port",
                        str(mock_srv.port),
                        "--state-root",
                        str(sr),
                        "--data-dir",
                        str(tmp / "cli_data"),
                        "--json",
                    ],
                    env=cli_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(cli_run.returncode, 0, cli_run.stderr)
                cli_json = json.loads(cli_run.stdout)
                self.assertTrue(cli_json["ok"])
                self.assertEqual(cli_json["metrics"]["decode_tok_per_s"], 200.0)
            finally:
                mock_srv.close()


if __name__ == "__main__":
    unittest.main()
