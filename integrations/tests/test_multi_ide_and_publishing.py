import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import install_hosts  # noqa: E402
import stage_into_monorepo  # noqa: E402
import verify_public_readiness  # noqa: E402


class MultiIdeAndPublicPackagingTests(unittest.TestCase):
    def test_public_readiness_audit_passes(self) -> None:
        errs = verify_public_readiness.run_audit()
        self.assertEqual(errs, [], f"Public readiness audit failed: {errs}")

    def test_vsix_extension_archive_and_manifest(self) -> None:
        vsix = ROOT / "dist" / "tokspur-vscode.vsix"
        self.assertTrue(vsix.is_file())
        with zipfile.ZipFile(vsix, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("extension.vsixmanifest", names)
            self.assertIn("extension/package.json", names)
            self.assertIn("extension/extension.js", names)
            self.assertIn("extension/server/tokspur_ag_mcp.py", names)
            self.assertIn("extension/server/ui/dist/app.html", names)

            manifest_root = ET.fromstring(zf.read("extension.vsixmanifest"))
            xml_str = ET.tostring(manifest_root, encoding="unicode")
            self.assertIn('Publisher="san-digital"', xml_str)
            self.assertIn('Id="tokspur"', xml_str)

            ext_pkg = json.loads(zf.read("extension/package.json").decode("utf-8"))
            providers = ext_pkg["contributes"]["mcpServerDefinitionProviders"]
            self.assertEqual(providers[0]["id"], "tokspur.mcp")
            lm_providers = ext_pkg["contributes"]["languageModelChatProviders"]
            self.assertEqual(lm_providers[0]["vendor"], "tokspur")

    def test_multi_ide_installers_preserve_existing_configs_and_permissions(self) -> None:
        mcp_script = ROOT / "bin" / "tokspur_ag_mcp.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)

            # 1. Cursor: preserves 0600 permissions and existing servers + installs skill/agent
            cursor_cfg = home / ".cursor" / "mcp.json"
            cursor_cfg.parent.mkdir(parents=True)
            cursor_cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "echo"}}}), encoding="utf-8")
            cursor_cfg.chmod(0o600)
            install_hosts.install_cursor(ROOT, mcp_script, home)
            cur_merged = json.loads(cursor_cfg.read_text(encoding="utf-8"))
            self.assertIn("other", cur_merged["mcpServers"])
            self.assertIn("tokspur", cur_merged["mcpServers"])
            self.assertEqual(cursor_cfg.stat().st_mode & 0o777, 0o600)
            self.assertTrue((home / ".cursor" / "skills" / "tokspur" / "SKILL.md").is_file())
            self.assertTrue((home / ".cursor" / "agents" / "tokspur-reviewer.md").is_file())

            # 2. VS Code: uses `"servers"` top-level key and preserves `"inputs"`
            vscode_cfg = home / "Library/Application Support/Code/User/mcp.json"
            vscode_cfg.parent.mkdir(parents=True)
            vscode_cfg.write_text(
                json.dumps({"inputs": [{"id": "tok"}], "servers": {"github": {"type": "http"}}}),
                encoding="utf-8",
            )
            install_hosts.install_vscode(mcp_script, home)
            vs_merged = json.loads(vscode_cfg.read_text(encoding="utf-8"))
            self.assertEqual(vs_merged["inputs"], [{"id": "tok"}])
            self.assertIn("github", vs_merged["servers"])
            self.assertEqual(vs_merged["servers"]["tokspur"]["type"], "stdio")

            # 3. Windsurf: merges into mcpServers
            ws_cfg = install_hosts.install_windsurf(mcp_script, home)
            self.assertIn("tokspur", json.loads(ws_cfg.read_text(encoding="utf-8"))["mcpServers"])

            # 4. Zed: merges context_servers + language_models.openai_compatible, and refuses clobbering JSONC comments
            zed_cfg = install_hosts.install_zed(mcp_script, home)
            assert zed_cfg is not None
            zed_data = json.loads(zed_cfg.read_text(encoding="utf-8"))
            self.assertIn("tokspur", zed_data["context_servers"])
            self.assertEqual(
                zed_data["language_models"]["openai_compatible"]["tokspur"]["api_url"],
                "http://127.0.0.1:18081/v1",
            )
            jsonc_zed = home / "custom_zed.json"
            jsonc_zed.write_text("// user comment\n{\n  \"vim_mode\": true\n}\n", encoding="utf-8")
            self.assertIsNone(install_hosts.install_zed(mcp_script, home, config_override=jsonc_zed))
            self.assertIn("// user comment", jsonc_zed.read_text(encoding="utf-8"))

            # 5. OpenCode & Gemini CLI
            oc_cfg = install_hosts.install_opencode(mcp_script, home)
            oc_data = json.loads(oc_cfg.read_text(encoding="utf-8"))
            self.assertIn("tokspur", oc_data["provider"])
            self.assertIn("tokspur", oc_data["mcp"])

            gm_cfg = install_hosts.install_gemini_cli(mcp_script, home)
            self.assertIn("tokspur", json.loads(gm_cfg.read_text(encoding="utf-8"))["mcpServers"])

    def test_new_cli_launchers_and_npm_bin_wrapper(self) -> None:
        for launcher in ("tokspur-aider", "tokspur-gemini", "tokspur-opencode"):
            res = subprocess.run(
                [sys.executable, str(ROOT / "bin" / launcher), "--check"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{launcher} --check failed: {res.stderr}")
            self.assertIsInstance(json.loads(res.stdout), dict)

        node_res = subprocess.run(
            ["node", str(ROOT / "bin" / "tokspur-mcp.mjs"), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(node_res.returncode, 0, f"tokspur-mcp.mjs --help failed: {node_res.stderr}")
        self.assertIn("tokspur MCP server and local model controls", node_res.stdout)

    def test_stage_into_monorepo_complies_with_prepare_publication_private_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_monorepo = Path(tmpdir) / "tokspur-checkout"
            fake_monorepo.mkdir()
            summary = stage_into_monorepo.stage_into_monorepo(fake_monorepo)
            self.assertGreater(summary["staged_file_count"], 25)
            self.assertTrue((fake_monorepo / "integrations" / "server.json").is_file())
            self.assertTrue((fake_monorepo / "integrations" / "rules" / "tokspur.mdc").is_file())
            self.assertTrue((fake_monorepo / "integrations" / "ui" / "dist" / "app.html").is_file())
            self.assertTrue((fake_monorepo / ".github" / "workflows" / "integrations-release.yml").is_file())

            # Root marketplace pointers point directly to `./integrations`
            root_claude_mp = json.loads((fake_monorepo / ".claude-plugin" / "marketplace.json").read_text())
            self.assertEqual(root_claude_mp["plugins"][0]["source"], "./integrations")
            root_cursor_mp = json.loads((fake_monorepo / ".cursor-plugin" / "marketplace.json").read_text())
            self.assertEqual(root_cursor_mp["plugins"][0]["source"], "./integrations")

            # Zero paths inside tokspur's `prepare_publication.py` PRIVATE_ROOTS
            for p in fake_monorepo.rglob("*"):
                rel_parts = p.relative_to(fake_monorepo).parts
                self.assertTrue(
                    stage_into_monorepo.TOKSPUR_PRIVATE_ROOTS.isdisjoint(set(rel_parts)),
                    f"Staged path {rel_parts} violates prepare_publication.py PRIVATE_ROOTS",
                )
                self.assertFalse(p.is_symlink())


if __name__ == "__main__":
    unittest.main()
