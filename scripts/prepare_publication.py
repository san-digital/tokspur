#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a private source snapshot with fresh Git history and no model assets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path, PurePosixPath

EMAIL = "807783+leecrossley@users.noreply.github.com"
PRIVATE_ROOTS = {
    ".agents",
    ".claude",
    ".codex",
    ".cursor",
    ".tokspur",
    "build",
    "node_modules",
    "target",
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
}


def excluded_from_publication(path: PurePosixPath) -> bool:
    return path.parts[:1] == ("private",) or path.as_posix() in {
        "AGENTS.md",
        ".agents/skills/ponytail/SKILL.md",
        ".agents/skills/ponytail/LICENSE",
        ".agents/skills/ponytail-review/SKILL.md",
        ".agents/skills/ponytail-review/LICENSE",
        ".github/workflows/private-lab.yml",
        "rust/crates/tokspur-server/examples/replay_failed_stream.rs",
    }


def git(root: Path, *arguments: str, env: dict | None = None) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", *arguments],
        env=env,
        stderr=subprocess.PIPE,
    )


def service_identity(address: str) -> bool:
    local, _, domain = address.lower().rpartition("@")
    return (
        not address
        or "noreply" in domain
        or bool(re.fullmatch(r"(?:.*[+._-])?no[._-]?reply(?:[+._-].*)?", local))
    )


BASELINE = Path(__file__).resolve().parents[1] / "private/publication-base.json"
PUBLIC_REPOSITORY = "https://github.com/san-digital/tokspur.git"
# Each entry pins a public blob and, for duplicates, the copy that stays in the export.
LICENCE_REVIEW = "1c9f983c1265d58f3abfc0e021c3284f1feea146"
LICENCE_REMOVALS = {
    "native/third_party/omlx/LICENSE": (
        "f9ad266467e436d44150cc53ec6d5ce0a24dc242",
        None,
    ),
    "native/third_party/splash/LICENSE": (
        "d645695673349e3947e8e5ae42332d0ac3164cd7",
        "LICENSE",
    ),
    "third_party/UNICODE-LICENSE.txt": (
        "56da58912807030b451a4700687d5bd02c72d6ed",
        "native/data/UNICODE-LICENSE.txt",
    ),
}
VERSION_FILES = {
    "pyproject.toml",
    "src/tokspur/__init__.py",
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "rust/tools/diff/chat-response/Cargo.lock",
}


class PublicationConflict(ValueError):
    """A comparison failure that can be reported without exposing credentials."""


def reviewed_public(source: Path, commit: str) -> str:
    """Reject older private branches even when public main has not moved."""
    try:
        pair = json.loads(BASELINE.read_text())
        private, public = pair["private"], pair["public"]
        if not all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in (private, public)):
            raise ValueError("Expected two full commit IDs")
        git(source, "merge-base", "--is-ancestor", private, commit)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as error:
        raise PublicationConflict(
            "Cannot confirm the selected revision includes the reviewed private sync. Check the comparison commits and fetch the full history."
        ) from error
    return public


def tracked_files(root: Path, revision: str, env: dict) -> dict[str, tuple[str, str]]:
    files = {}
    for record in git(root, "ls-tree", "-rz", revision, env=env).split(b"\0"):
        if record:
            header, name = record.split(b"\t", 1)
            mode, _, oid = header.decode().split()
            files[name.decode()] = (mode, oid)
    return files


def version_neutral(path: str, data: bytes, version: str) -> bytes:
    """Mask only release declarations and local workspace versions. Preserve all other bytes."""
    if path.endswith("Cargo.lock"):
        blocks = data.split(b"[[package]]\n")
        for i, block in enumerate(blocks):
            if (
                block.startswith(b'name = "tokspur-')
                and not block.startswith(b'name = "tokspur-text-diff"')
                and b"\nsource = " not in block
            ):
                blocks[i] = block.replace(
                    f'\nversion = "{version}"\n'.encode(), b"\nVERSION\n", 1
                )
        return b"[[package]]\n".join(blocks)
    python = path == "src/tokspur/__init__.py"
    section = b"[project]" if path == "pyproject.toml" else b"[workspace.package]"
    key = "__version__" if python else "version"
    declaration = f'{key} = "{version}"'.encode()
    active = python
    lines = data.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not python and line.startswith(b"["):
            active = line.rstrip() == section
        if active and line.rstrip(b"\n") == declaration:
            lines[i] = line.replace(declaration, b"VERSION")
            break
    return b"".join(lines)


def check_public(snapshot: Path, *, reviewed: str, env: dict) -> dict:
    """Compare Git objects across independent histories without checking out public code."""
    env = {**env, "GIT_TERMINAL_PROMPT": "0"}
    with tempfile.TemporaryDirectory(prefix="public-", dir=snapshot.parent) as folder:
        public = Path(folder)
        try:
            git(public, "init", "--bare", "--quiet", env=env)
            git(
                public,
                "fetch",
                "--no-tags",
                "--quiet",
                PUBLIC_REPOSITORY,
                "refs/heads/main",
                env=env,
            )
            tip = git(public, "rev-parse", "FETCH_HEAD", env=env).decode().strip()
            git(public, "merge-base", "--is-ancestor", reviewed, tip, env=env)
        except subprocess.CalledProcessError as error:
            raise PublicationConflict(
                "Cannot verify public main against the reviewed commit"
            ) from error

        previous = tracked_files(public, reviewed, env)
        current = tracked_files(public, tip, env)
        candidate = tracked_files(snapshot, "HEAD", env)
        candidate.pop("PUBLICATION_SOURCE.json", None)
        conflicts = []
        private_changes = []
        versions = []

        def normalised(root, files, path):
            def read(name):
                return git(root, "cat-file", "blob", files[name][1], env=env)

            try:
                manifest = tomllib.loads(read("pyproject.toml").decode())
                version = manifest["project"]["version"]
            except (KeyError, TypeError, ValueError) as error:
                raise PublicationConflict(
                    "Cannot read the project version from pyproject.toml"
                ) from error
            return version_neutral(path, read(path), version)

        for name in sorted(current.keys() | candidate.keys()):
            live, new = current.get(name), candidate.get(name)
            if live == new:
                continue
            if new is None and reviewed == LICENCE_REVIEW and name in LICENCE_REMOVALS:
                blob, retained = LICENCE_REMOVALS[name]
                if live == previous.get(name) == ("100644", blob) and (
                    retained is None or candidate.get(retained) == live
                ):
                    private_changes.append(name)
                    continue
            if live and new and live[0] == new[0] and name in VERSION_FILES:
                if normalised(public, current, name) == normalised(
                    snapshot, candidate, name
                ):
                    versions.append(name)
                    continue
            # A private edit is safe only when the public file is still at its reviewed revision.
            if not new or live != previous.get(name) or (live and live[0] != new[0]):
                conflicts.append(name)
            else:
                private_changes.append(name)
        if conflicts:
            raise PublicationConflict(
                f"Export would overwrite changes on public main {tip}. Review: "
                + ", ".join(repr(path) for path in conflicts)
            )
        latest = git(
            public,
            "ls-remote",
            "--exit-code",
            PUBLIC_REPOSITORY,
            "refs/heads/main",
            env=env,
        )
        if latest.split()[0] != tip.encode():
            raise PublicationConflict(
                "Public main moved during comparison. Run the export again."
            )
        return {
            "public_commit": tip,
            "reviewed_public": reviewed,
            "private_changes": private_changes,
            "version_only": versions,
        }


def prepare(source: Path, output: Path, *, revision: str = "HEAD") -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError(
            "publication output must be new and outside the source checkout"
        )
    commit = (
        git(
            source,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{revision}^{{commit}}",
        )
        .decode()
        .strip()
    )
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("publication requires a complete Git commit")
    reviewed = reviewed_public(source, commit)
    tree = git(source, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    entries = []
    for record in git(source, "ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
        if not record:
            continue
        header, name_bytes = record.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        name = name_bytes.decode("utf-8")
        path = PurePosixPath(name)
        if excluded_from_publication(path):
            continue
        if (
            mode not in {"100644", "100755"}
            or kind != "blob"
            or path.is_absolute()
            or ".." in path.parts
            or any(part in PRIVATE_ROOTS for part in path.parts)
            or any(character in name for character in "\r\n\t\\")
            or path.name in {".env", "id_rsa", "id_ed25519"}
            or path.name.startswith(".env.")
            or path.suffix.lower() in PRIVATE_SUFFIXES
        ):
            raise ValueError(f"publication refuses this tracked path: {name}")
        entries.append((name, oid))
    identities = {
        address.lower().encode()
        for address in git(source, "log", "--all", "--format=%ae%n%ce")
        .decode()
        .splitlines()
        if not service_identity(address)
    }
    total = 0
    for name, oid in entries:
        size = int(git(source, "cat-file", "-s", oid))
        total += size
        if size > 64 << 20 or total > 512 << 20:
            raise ValueError("publication source exceeds its byte budget")
        content = git(source, "cat-file", "blob", oid).lower()
        if any(address in content for address in identities):
            raise ValueError(
                f"tracked content contains a historical contact identity: {name}"
            )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="publication-", dir=output.parent
    ) as temporary:
        work = Path(temporary)
        snapshot = work / "source"
        snapshot.mkdir(mode=0o700)
        archive = git(source, "archive", "--format=tar", commit)
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            members = [
                member
                for member in stream.getmembers()
                if not excluded_from_publication(PurePosixPath(member.name))
            ]
            stream.extractall(snapshot, members=members, filter="data")
        for name, oid in entries:
            path = snapshot / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"archive omitted a tracked source file: {name}")
            if path.read_bytes() != git(source, "cat-file", "blob", oid):
                raise ValueError(f"archive changed a tracked source file: {name}")
        metadata = {
            "schema": 1,
            "source_commit": commit,
            "source_tree": tree,
            "history": "Fresh snapshot. Private development history, PR refs and Actions logs are excluded.",
            "model_assets": False,
        }
        metadata_path = snapshot / "PUBLICATION_SOURCE.json"
        if metadata_path.exists():
            raise ValueError("source already contains a publication snapshot receipt")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        subprocess.run(
            ["git", "init", "--quiet", "--initial-branch=main", str(snapshot)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        environment = dict(os.environ)
        for key in tuple(environment):
            if key.startswith("GIT_"):
                del environment[key]
        timestamp = git(source, "show", "-s", "--format=%cI", commit).decode().strip()
        environment.update(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL="/dev/null",
            GIT_AUTHOR_NAME="San Digital",
            GIT_AUTHOR_EMAIL=EMAIL,
            GIT_COMMITTER_NAME="San Digital",
            GIT_COMMITTER_EMAIL=EMAIL,
            GIT_AUTHOR_DATE=timestamp,
            GIT_COMMITTER_DATE=timestamp,
        )
        git(snapshot, "add", "--all", env=environment)
        git(
            snapshot,
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "prepare source for publication",
            env=environment,
        )
        published = git(snapshot, "rev-parse", "HEAD", env=environment).decode().strip()
        for name, oid in entries:
            if git(snapshot, "show", f"HEAD:{name}", env=environment) != git(
                source, "cat-file", "blob", oid
            ):
                raise ValueError(f"Git changed a source or notice byte: {name}")
        if (
            git(snapshot, "rev-list", "--count", "HEAD", env=environment).strip()
            != b"1"
        ):
            raise ValueError("publication snapshot retained earlier history")
        bundle = work / "source.bundle"
        git(
            snapshot,
            "bundle",
            "create",
            str(bundle),
            "refs/heads/main",
            "HEAD",
            env=environment,
        )
        git(snapshot, "bundle", "verify", str(bundle), env=environment)
        git(snapshot, "fsck", "--strict", "--no-reflogs", env=environment)
        comparison = check_public(snapshot, reviewed=reviewed, env=environment)
        receipt = {
            **metadata,
            "comparison": comparison,
            "snapshot_commit": published,
            "tracked_source_files": len(entries),
            "excluded_contact_identities": len(identities),
            "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        }
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        work.rename(output)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = prepare(
            arguments.source, arguments.output, revision=arguments.revision
        )
    except PublicationConflict as error:
        parser.exit(1, f"publication snapshot failed: {error}\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"publication snapshot failed: {type(error).__name__}\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
