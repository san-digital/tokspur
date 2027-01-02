# SPDX-License-Identifier: Apache-2.0
"""Console script wrappers locating either the repo scripts or packaged wheel bundle."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def _locate_root() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    if (repo_root / "bin" / "tokspur_ag_mcp.py").is_file():
        return repo_root
    bundled = pkg_dir / "bundle"
    if (bundled / "bin" / "tokspur_ag_mcp.py").is_file():
        return bundled
    installed = Path.home() / ".gemini" / "config" / "plugins" / "tokspur"
    if (installed / "bin" / "tokspur_ag_mcp.py").is_file():
        return installed
    raise FileNotFoundError("Could not locate tokspur integration bundle; run `tokspur-install` or `./install.sh`.")


def _exec_script(rel_path: str) -> None:
    target = _locate_root() / rel_path
    sys.path.insert(0, str(target.parent))
    runpy.run_path(str(target), run_name="__main__")


def run_mcp() -> None:
    _exec_script("bin/tokspur_ag_mcp.py")


def run_gemini_gateway() -> None:
    _exec_script("bin/tokspur_gemini_gateway.py")


def run_installer() -> None:
    _exec_script("scripts/install_hosts.py")


def run_profiler() -> None:
    _exec_script("bin/tokspur-profile")
