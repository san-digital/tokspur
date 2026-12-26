#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check source and licence records without downloading models or executing upstream code."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tokenize
import tomllib
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "native/third_party/sources.json"
DRAFTER_MANIFEST = "drafter/sources.json"
# Source archives lack the Git history needed to check retired files against their original revisions.
RETIRED_CONTROLS_SHA256 = (
    "b98478c53644b0563f5ff9b8566ffd838e137bd8ce94a46aa020d35be328aec7"
)
MAX_SOURCE = 5 << 20
PROJECT = re.compile(
    r"llama\.cpp|oMLX|mlx-vlm|Splash|m5-max-kernels|z-lab/dflash|ggml authors", re.I
)
COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
SOURCE_SUFFIXES = {".cpp", ".hpp", ".h", ".metal", ".mm", ".inc"}


def source_comments(text: str, suffix: str) -> list[str]:
    if suffix == ".py":
        return [
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(text).readline)
            if tok.type == tokenize.COMMENT
        ]
    return COMMENTS.findall(text)


def need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def relative(name: str) -> PurePosixPath:
    need(isinstance(name, str), "source path must be text")
    path = PurePosixPath(name)
    need(
        isinstance(name, str)
        and bool(name)
        and not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == name
        and "\\" not in name,
        "source path must be relative and canonical",
    )
    return path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def local_bytes(root: Path, name: str) -> bytes:
    path = root / relative(name)
    need(path.resolve().is_relative_to(root.resolve()), "source path leaves checkout")
    need(path.is_file() and not path.is_symlink(), "source file is missing or unsafe")
    need(path.stat().st_size <= MAX_SOURCE, "source file exceeds audit bound")
    return path.read_bytes()


def read_manifest(root: Path) -> dict:
    runtime = json.loads(local_bytes(root, MANIFEST))
    training = json.loads(local_bytes(root, DRAFTER_MANIFEST))
    need(
        runtime.get("schema") == training.get("schema") == 1,
        "unsupported source manifest",
    )
    need(
        "drafter_files" not in runtime
        and all(
            p.get("distribution", "runtime") == "runtime" for p in runtime["projects"]
        ),
        "runtime manifest includes training sources",
    )
    need(
        not {"native_files", "rust_files"}.intersection(training)
        and all(p.get("distribution") == "source-only" for p in training["projects"]),
        "training manifest includes runtime sources",
    )
    runtime["projects"].extend(training["projects"])
    runtime["drafter_files"] = training["drafter_files"]
    return runtime


def validate(root: Path, *, fetch: bool = False, opener=None) -> dict:
    manifest = read_manifest(root)
    projects = {}
    fetched = 0
    for project in manifest["projects"]:
        name = project["id"]
        need(name not in projects, "duplicate source project")
        projects[name] = project
        need(
            re.fullmatch(r"[0-9a-f]{40}", project["revision"]),
            "full source commit required",
        )
        need(
            re.fullmatch(
                r"https://github.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
                project["repository"],
            ),
            "source repository must be an explicit GitHub project",
        )
        need(
            project["pin_kind"] == "recorded-source",
            "only recorded sources belong in distributed manifests",
        )
        licence = local_bytes(root, project["licence_file"])
        need(
            digest(licence) == project["licence_sha256"],
            "bundled licence differs from source record",
        )
        seen = set()
        for source in project["files"]:
            relative(source["path"])
            need(source["path"] not in seen, "duplicate upstream file")
            seen.add(source["path"])
            need(
                re.fullmatch(r"[0-9a-f]{64}", source["sha256"]),
                "source SHA-256 required",
            )
            need(0 < source["bytes"] <= MAX_SOURCE, "upstream file exceeds audit bound")
            if source["path"] == "LICENSE":
                need(
                    source["sha256"] == project["licence_sha256"]
                    and source["bytes"] == len(licence)
                    and source.get("lines") == len(licence.splitlines()),
                    f"{name} upstream licence differs from the bundled copy",
                )
            if fetch:
                repository = project["repository"].removeprefix("https://github.com/")
                url = f"https://raw.githubusercontent.com/{repository}/{project['revision']}/{source['path']}"
                with (opener or urllib.request.urlopen)(url, timeout=30) as response:
                    data = response.read(MAX_SOURCE + 1)
                need(
                    len(data) == source["bytes"] and digest(data) == source["sha256"],
                    "upstream bytes differ from source record",
                )
                fetched += 1
        need("LICENSE" in seen, f"{name} upstream licence is missing")
        if name == "Splash":
            notices = local_bytes(root, "native/third_party/splash/THIRD_PARTY_NOTICES")
            need(
                any(
                    row["path"] == "THIRD_PARTY_NOTICES"
                    and row["sha256"] == digest(notices)
                    and row["bytes"] == len(notices)
                    and row.get("lines") == len(notices.splitlines())
                    for row in project["files"]
                ),
                "Splash upstream notices are missing or differ from the bundled copy",
            )

    listed = {}
    for key, prefix, kind, runtime_shipped in (
        ("native_files", "native/", "native", True),
        ("rust_files", "rust/", "Rust", True),
        ("drafter_files", "drafter/", "drafter", False),
    ):
        for entry in manifest.get(key, []):
            name = entry["path"]
            need(name.startswith(prefix), f"{kind} source path required")
            need(name not in listed, f"duplicate {kind} source")
            listed[name] = entry
            need(
                digest(local_bytes(root, name)) == entry["sha256"],
                f"{kind} source review has drifted",
            )
            need(set(entry["sources"]) <= projects.keys(), "unknown source project")
            if runtime_shipped:
                need(
                    all(
                        projects[source].get("distribution", "runtime") == "runtime"
                        for source in entry["sources"]
                    ),
                    "runtime source cites a source-only project",
                )
            need(
                entry["status"]
                in {"recorded-adaptation", "reviewed-baseline", "unresolved"},
                "invalid source status",
            )

    for directory, suffixes, kind in (
        ("native/kernels", SOURCE_SUFFIXES, "native"),
        ("native/src", SOURCE_SUFFIXES, "native"),
        ("native/include", SOURCE_SUFFIXES, "native"),
        ("rust/crates", {".rs"}, "Rust"),
        ("drafter", {".py"}, "drafter"),
    ):
        for path in (root / directory).rglob("*"):
            if path.suffix not in suffixes or not path.is_file():
                continue
            text = local_bytes(root, path.relative_to(root).as_posix()).decode("utf-8")
            if any(
                PROJECT.search(comment)
                for comment in source_comments(text, path.suffix)
            ):
                need(
                    path.relative_to(root).as_posix() in listed,
                    f"credited {kind} source is unrecorded",
                )

    need(
        {source for entry in listed.values() for source in entry["sources"]}
        == projects.keys(),
        "source project has no recorded use",
    )
    gaps = manifest["unresolved"]
    need(len({gap["id"] for gap in gaps}) == len(gaps), "duplicate source gap")
    affected = set()
    for gap in gaps:
        need(
            gap["reason"] and gap["resolution"],
            "source gap needs evidence and follow-up",
        )
        need(set(gap["files"]) <= listed.keys(), "source gap names an unknown file")
        affected.update(gap["files"])
    need(
        affected
        == {name for name, entry in listed.items() if entry["status"] == "unresolved"},
        "unresolved source files and gaps disagree",
    )
    controls = []
    for retired in manifest.get("retired_sources", []):
        need(retired["reason"] and retired["resolution"], "retirement needs evidence")
        need(
            re.fullmatch(r"[0-9a-f]{40}", retired["control_revision"]),
            "retirement needs a full control revision",
        )
        for name in retired["removed_files"]:
            need(
                not (root / relative(name)).exists(),
                "removed source has returned",
            )
        for control in retired["control_files"]:
            relative(control["path"])
            need(
                re.fullmatch(r"[0-9a-f]{64}", control["sha256"]),
                "retirement needs a control hash",
            )
            controls.append(
                (
                    retired["id"],
                    retired["control_revision"],
                    control["path"],
                    control["sha256"],
                )
            )
    need(
        digest(json.dumps(sorted(controls)).encode()) == RETIRED_CONTROLS_SHA256,
        "historical control records have changed",
    )
    retired_symbols = manifest.get("retired_shader_symbols", [])
    for symbol in retired_symbols:
        need(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol), "invalid retired symbol")
    if retired_symbols:
        pattern = re.compile(r"\b(?:" + "|".join(retired_symbols) + r")\b")
        for path in (root / "native/kernels").glob("*.metal"):
            need(
                not pattern.search(path.read_text()),
                "removed shader implementation has returned",
            )
    model = manifest["model_licence"]
    need(
        digest(local_bytes(root, model["file"])) == model["sha256"],
        "retained model licence differs from source record",
    )
    need(
        digest(local_bytes(root, "profiles/flash-next-assets.json"))
        == model["asset_manifest_sha256"],
        "model assets changed without a licence review",
    )
    need(
        model["review_status"]
        in {"owner-review-required", "confirmed", "runtime-only"},
        "invalid model licence review status",
    )
    if model["review_status"] == "runtime-only":
        scope = model["distribution_scope"]
        need(
            all(
                scope[key] is False
                for key in (
                    "weights",
                    "derived_packs",
                    "derived_text",
                    "commercial_model_authorisation",
                )
            )
            and bool(scope["review"]),
            "runtime publication must grant no model rights or distribute model assets",
        )
    need(
        re.fullmatch(
            r"https://huggingface.co/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/raw/[0-9a-f]{40}/LICENSE",
            model["source"],
        ),
        "model licence needs a pinned source document",
    )
    if fetch:
        with (opener or urllib.request.urlopen)(
            model["source"], timeout=30
        ) as response:
            data = response.read(MAX_SOURCE + 1)
        need(
            digest(data) == model["sha256"],
            "upstream model licence differs from retained text",
        )
    standard = manifest["rust_standard_library"]
    toolchain = tomllib.loads(local_bytes(root, "rust/rust-toolchain.toml").decode())
    need(
        standard["toolchain"] == toolchain["toolchain"]["channel"],
        "Rust toolchain changed without reviewing library notices",
    )
    need(
        digest(local_bytes(root, standard["file"])) == standard["sha256"],
        "Rust library notice differs from source record",
    )
    need(
        re.fullmatch(r"[0-9a-f]{40}", standard["rustc_commit"]),
        "full Rust source commit required",
    )
    return {
        "projects": len(projects),
        "native_files": len(manifest["native_files"]),
        "rust_files": len(manifest.get("rust_files", [])),
        "drafter_files": len(manifest.get("drafter_files", [])),
        "upstream_files_fetched": fetched,
        "unresolved": [gap["id"] for gap in gaps],
        "retired_source_claims": [
            row["id"] for row in manifest.get("retired_sources", [])
        ],
        "model_licence_review": model["review_status"],
        "rust_toolchain": standard["toolchain"],
        "publication_ready": not gaps
        and model["review_status"] in {"confirmed", "runtime-only"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="verify pinned public source bytes"
    )
    parser.add_argument(
        "--publication", action="store_true", help="refuse unresolved source claims"
    )
    args = parser.parse_args()
    try:
        result = validate(ROOT, fetch=args.fetch)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"source review failed: {type(error).__name__}\n")
    print(json.dumps(result, sort_keys=True))
    return 2 if args.publication and not result["publication_ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
