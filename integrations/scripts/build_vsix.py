#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a publish-ready VS Code / Open VSX extension package (`dist/tokspur-vscode.vsix`).

Uses pure Python 3.10+ standard library (Open Packaging Conventions ZIP archive)
so builds stay deterministic and require zero global `vsce` npm installation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.sax.saxutils as saxutils
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_mcpb import _make_icon_png  # noqa: E402


def _content_types_xml() -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension=".json" ContentType="application/json"/>'
        '<Default Extension=".js" ContentType="application/javascript"/>'
        '<Default Extension=".py" ContentType="text/x-python"/>'
        '<Default Extension=".html" ContentType="text/html"/>'
        '<Default Extension=".md" ContentType="text/markdown"/>'
        '<Default Extension=".png" ContentType="image/png"/>'
        '<Default Extension=".vsixmanifest" ContentType="text/xml"/>'
        '<Default Extension=".txt" ContentType="text/plain"/>'
        "</Types>\n"
    ).encode("utf-8")


def _vsix_manifest_xml(pkg: dict) -> bytes:
    pub = saxutils.escape(pkg["publisher"])
    name = saxutils.escape(pkg["name"])
    ver = saxutils.escape(pkg["version"])
    disp = saxutils.escape(pkg.get("displayName", name))
    desc = saxutils.escape(pkg.get("description", ""))
    tags = saxutils.escape(",".join(pkg.get("keywords", [])))
    cats = saxutils.escape(",".join(pkg.get("categories", ["AI"])))
    eng = saxutils.escape(pkg.get("engines", {}).get("vscode", "^1.99.0"))
    repo = saxutils.escape(pkg.get("repository", {}).get("url", "https://github.com/san-digital/tokspur"))

    return f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{name}" Version="{ver}" Publisher="{pub}" />
    <DisplayName>{disp}</DisplayName>
    <Description xml:space="preserve">{desc}</Description>
    <Tags>{tags}</Tags>
    <Categories>{cats}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{eng}" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value="{repo}" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Getstarted" Value="https://tokspur.com" />
    </Properties>
    <License>extension/LICENSE.txt</License>
    <Icon>extension/icon.png</Icon>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code" />
  </Installation>
  <Dependencies />
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE.txt" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/icon.png" Addressable="true" />
  </Assets>
</PackageManifest>
""".encode("utf-8")


def build_vsix() -> Path:
    ext_dir = ROOT / "extensions" / "vscode"
    pkg = json.loads((ext_dir / "package.json").read_text(encoding="utf-8"))
    app_html = ROOT / "ui" / "dist" / "app.html"
    if not app_html.is_file():
        raise FileNotFoundError(f"Missing {app_html}; run `npm run build:ui` first.")

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_vsix = dist_dir / "tokspur-vscode.vsix"

    icon_bytes = _make_icon_png(128, 128)
    files: dict[str, bytes] = {
        "[Content_Types].xml": _content_types_xml(),
        "extension.vsixmanifest": _vsix_manifest_xml(pkg),
        "extension/package.json": json.dumps(pkg, indent=2).encode("utf-8") + b"\n",
        "extension/extension.js": (ext_dir / "extension.js").read_bytes(),
        "extension/README.md": (ext_dir / "README.md").read_bytes(),
        "extension/LICENSE.txt": (ROOT / "LICENSE").read_bytes(),
        "extension/icon.png": icon_bytes,
        "extension/server/tokspur_ag_mcp.py": (ROOT / "bin" / "tokspur_ag_mcp.py").read_bytes(),
        "extension/server/tokspur_gemini_gateway.py": (ROOT / "bin" / "tokspur_gemini_gateway.py").read_bytes(),
        "extension/server/ui/dist/app.html": app_html.read_bytes(),
    }

    with zipfile.ZipFile(out_vsix, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in sorted(files.items()):
            info = zipfile.ZipInfo(arcname)
            is_exec = arcname.endswith(".py")
            info.external_attr = (0o755 << 16) if is_exec else (0o644 << 16)
            zf.writestr(info, payload)

    print(f"Built VS Code / Open VSX Extension: {out_vsix} ({out_vsix.stat().st_size / 1024:.1f} KiB)")
    return out_vsix


if __name__ == "__main__":
    build_vsix()
