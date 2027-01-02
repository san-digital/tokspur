#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a spec-compliant Claude Desktop Extension archive (`dist/tokspur.mcpb`)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent.parent


def _in_tokspur_t(gx: float, gy: float) -> bool:
    """Exact 160x160 coordinate hit-test for the official tokspur commit-point `t`."""
    # Left crossbar: [28..49] x [44..68]
    if 28.0 <= gx <= 49.0 and 44.0 <= gy <= 68.0:
        return True
    # Vertical stem: [48..76] x [16..111]
    if 48.0 <= gx <= 76.0 and 16.0 <= gy <= 111.0:
        return True
    # Right tail cap: [83..90] x [120..144]
    if 83.0 <= gx <= 90.0 and 120.0 <= gy <= 144.0:
        return True
    # Bottom-left quarter elliptical hook centered at (84, 110):
    # outer rx=36, ry=34; inner rx=8, ry=10; quadrant gx <= 84, gy >= 110
    if gx <= 84.0 and gy >= 110.0:
        dx = 84.0 - gx
        dy = gy - 110.0
        outer = (dx / 36.0) ** 2 + (dy / 34.0) ** 2 <= 1.0
        inner = (dx / 8.0) ** 2 + (dy / 10.0) ** 2 < 1.0
        if outer and not inner:
            return True
    return False


def _in_tokspur_spur(gx: float, gy: float) -> bool:
    """Exact 160x160 coordinate hit-test for the 1:2 vermilion spur polygon
    (86,44) -> (132,44) -> (120,68) -> (86,68).
    """
    if not (44.0 <= gy <= 68.0 and gx >= 86.0):
        return False
    right_edge = 132.0 - 0.5 * (gy - 44.0)
    return gx <= right_edge


def _make_icon_png(width: int = 128, height: int = 128) -> bytes:
    """Generate a crisp 4x4-supersampled 128x128 RGBA tokspur emblem PNG using pure Python stdlib."""
    rows: list[bytes] = []
    bg = (23, 20, 15)       # #17140F obsidian card
    fg_t = (245, 240, 230)  # #F5F0E6 bone `t`
    fg_s = (255, 106, 61)   # #FF6A3D vermilion spur
    samples = 4
    margin = 10.0
    radius = 24.0

    for y in range(height):
        row = bytearray([0])  # PNG filter type 0
        for x in range(width):
            acc_r = acc_g = acc_b = acc_a = 0.0
            for sy in range(samples):
                py = y + (sy + 0.5) / samples
                for sx in range(samples):
                    px = x + (sx + 0.5) / samples
                    # Rounded card hit-test
                    if not (margin <= px <= width - margin and margin <= py <= height - margin):
                        continue
                    rx = max(0.0, (margin + radius) - px, px - (width - margin - radius))
                    ry = max(0.0, (margin + radius) - py, py - (height - margin - radius))
                    if rx * rx + ry * ry > radius * radius:
                        continue

                    # Map card interior [10..118] -> 160x160 glyph space with 10% quiet zone
                    gx = ((px - margin) / (width - 2.0 * margin)) * 160.0
                    gy = ((py - margin) / (height - 2.0 * margin)) * 160.0

                    if _in_tokspur_spur(gx, gy):
                        cr, cg, cb = fg_s
                    elif _in_tokspur_t(gx, gy):
                        cr, cg, cb = fg_t
                    else:
                        cr, cg, cb = bg
                    acc_r += cr
                    acc_g += cg
                    acc_b += cb
                    acc_a += 255.0

            n = float(samples * samples)
            alpha = int(round(acc_a / n))
            if alpha == 0:
                row.extend((0, 0, 0, 0))
            else:
                hits = acc_a / 255.0
                row.extend(
                    (
                        int(round(acc_r / hits)),
                        int(round(acc_g / hits)),
                        int(round(acc_b / hits)),
                        alpha,
                    )
                )
        rows.append(bytes(row))

    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def build_mcpb() -> Path:
    manifest_path = ROOT / "mcpb" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("manifest_version") == "0.3", "Expected manifest_version 0.3"

    app_html = ROOT / "ui" / "dist" / "app.html"
    if not app_html.is_file():
        raise FileNotFoundError(f"Missing {app_html}; run `npm run build:ui` first.")

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_file = dist_dir / "tokspur.mcpb"

    files_to_pack: dict[str, bytes] = {
        "manifest.json": json.dumps(manifest, indent=2).encode("utf-8") + b"\n",
        "icon.png": _make_icon_png(128, 128),
        "README.md": (ROOT / "README.md").read_bytes(),
        "bin/tokspur_ag_mcp.py": (ROOT / "bin" / "tokspur_ag_mcp.py").read_bytes(),
        "bin/tokspur_gemini_gateway.py": (ROOT / "bin" / "tokspur_gemini_gateway.py").read_bytes(),
        "ui/dist/app.html": app_html.read_bytes(),
    }

    now_utc = time.gmtime()[:6]
    with zipfile.ZipFile(out_file, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, content in sorted(files_to_pack.items()):
            info = zipfile.ZipInfo(arcname, date_time=now_utc)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 << 16) if arcname.startswith("bin/") else (0o644 << 16)
            zf.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    print(f"Built Claude Desktop Extension: {out_file} ({out_file.stat().st_size / 1024:.1f} KiB)")
    return out_file


if __name__ == "__main__":
    build_mcpb()
