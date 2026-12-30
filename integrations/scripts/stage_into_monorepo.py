#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage publishable tokspur integrations into `<checkout>/integrations/`.

Keeps staged paths compatible with `scripts/prepare_publication.py` in `tokspur`
(`PRIVATE_ROOTS`, `PRIVATE_SUFFIXES`, no symlinks and no personal paths).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent

# Aligned with `scripts/prepare_publication.py` in `tokspur`
TOKSPUR_PRIVATE_ROOTS = {
    ".agents",
    ".claude",
    ".codex",
    ".cursor",
    ".tokspur",
    "build",
    "node_modules",
    "target",
}
STAGE_EXCLUDES = {
    *TOKSPUR_PRIVATE_ROOTS,
    ".git",
    ".github",
    "__pycache__",
    ".venv",
    "venv",
}
PRIVATE_SUFFIXES = {
    ".gguf",
    ".safetensors",
    ".jsonl",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".log",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".p12",
    ".p8",
    ".pem",
    ".key",
    ".pyc",
    ".pyo",
}


def stage_into_monorepo(
    monorepo_root: Path,
    subdir_name: str = "integrations",
    copy_workflow: bool = True,
    write_root_marketplace_pointers: bool = True,
) -> dict:
    monorepo = monorepo_root.expanduser().resolve()
    if not monorepo.is_dir():
        raise FileNotFoundError(f"Target repository directory does not exist: {monorepo}")

    dest = monorepo / subdir_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    staged_files: list[str] = []
    for src_path in sorted(ROOT.rglob("*")):
        rel = src_path.relative_to(ROOT)
        if rel.parts and rel.parts[0] == "dist":
            continue
        if any(part in STAGE_EXCLUDES or part.endswith(".egg-info") for part in rel.parts):
            continue
        if rel.name == ".DS_Store" or src_path.suffix.lower() in PRIVATE_SUFFIXES:
            continue
        if src_path.is_symlink():
            raise ValueError(f"Refusing to stage symlink (rejected by prepare_publication.py): {rel}")
        if src_path.is_dir():
            continue

        out_path = dest / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, out_path)
        is_exec = (
            (rel.parts[0] == "bin" or rel.name == "install.sh" or rel.parts[0] == "scripts")
            and os.access(src_path, os.X_OK)
        )
        os.chmod(out_path, 0o755 if is_exec else 0o644)
        staged_files.append(f"{subdir_name}/{rel.as_posix()}")

    workflow_src = ROOT / ".github" / "workflows" / "integrations-release.yml"
    if not workflow_src.is_file():
        workflow_src = ROOT.parent / ".github" / "workflows" / "integrations-release.yml"
    if copy_workflow and workflow_src.is_file():
        wf_dst = monorepo / ".github" / "workflows" / "integrations-release.yml"
        wf_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(workflow_src, wf_dst)
        os.chmod(wf_dst, 0o644)
        staged_files.append(".github/workflows/integrations-release.yml")

    if write_root_marketplace_pointers:
        claude_root_mp = monorepo / ".claude-plugin" / "marketplace.json"
        if not claude_root_mp.exists():
            claude_mp = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
            for p in claude_mp.get("plugins", []):
                p["source"] = f"./{subdir_name}"
            claude_root_mp.parent.mkdir(parents=True, exist_ok=True)
            claude_root_mp.write_text(json.dumps(claude_mp, indent=2) + "\n", encoding="utf-8")
            staged_files.append(".claude-plugin/marketplace.json")

        cursor_root_mp = monorepo / ".cursor-plugin" / "marketplace.json"
        if not cursor_root_mp.exists():
            cursor_mp = json.loads((ROOT / ".cursor-plugin" / "marketplace.json").read_text(encoding="utf-8"))
            for p in cursor_mp.get("plugins", []):
                p["source"] = f"./{subdir_name}"
            cursor_root_mp.parent.mkdir(parents=True, exist_ok=True)
            cursor_root_mp.write_text(json.dumps(cursor_mp, indent=2) + "\n", encoding="utf-8")
            staged_files.append(".cursor-plugin/marketplace.json")

    return {
        "monorepo": str(monorepo),
        "subdirectory": str(dest),
        "staged_file_count": len(staged_files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage tokspur integrations into <checkout>/integrations/")
    parser.add_argument("--monorepo", type=Path, required=True, help="Path to a tokspur repository checkout")
    parser.add_argument("--subdir", default="integrations", help="Subdirectory name inside checkout (default: integrations)")
    parser.add_argument("--no-workflow", action="store_true", help="Skip copying .github/workflows/integrations-release.yml")
    parser.add_argument("--no-root-marketplaces", action="store_true", help="Skip root .claude-plugin and .cursor-plugin marketplace pointers")
    args = parser.parse_args()

    summary = stage_into_monorepo(
        monorepo_root=args.monorepo,
        subdir_name=args.subdir,
        copy_workflow=not args.no_workflow,
        write_root_marketplace_pointers=not args.no_root_marketplaces,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
