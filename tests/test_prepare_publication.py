# SPDX-License-Identifier: Apache-2.0
"""Publication snapshots retain source notices while excluding private Git history."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def publisher(tmp_path, source):
    spec = importlib.util.spec_from_file_location(
        "publication", ROOT / "scripts/prepare_publication.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    public = tmp_path / "public"
    public.mkdir()
    git(public, "init", "--quiet", "--initial-branch=main")
    git(public, "commit", "--quiet", "--allow-empty", "-m", "public baseline")
    module.PUBLIC_REPOSITORY = str(public)
    module.BASELINE = tmp_path / "publication-base.json"
    module.BASELINE.write_text(
        json.dumps(
            {
                "public": git(public, "rev-parse", "HEAD").decode().strip(),
                "private": git(source, "rev-parse", "HEAD").decode().strip(),
            }
        )
    )
    return module


def git(path, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Source owner",
            "-c",
            "user.email=private-owner@example.invalid",
            *args,
        ],
        stderr=subprocess.DEVNULL,
    )


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "private-source"
    path.mkdir()
    git(path, "init", "--quiet", "--initial-branch=main")
    (path / "LICENSE").write_bytes(
        b"Copyright upstream contributors\r\nFull retained notice.\r\n"
    )
    (path / "private.txt").write_text("private-owner@example.invalid\n")
    git(path, "add", ".")
    git(path, "commit", "--quiet", "-m", "private fixture")
    (path / "private.txt").unlink()
    (path / "tool.sh").write_text("#!/bin/sh\nexit 0\n")
    (path / "tool.sh").chmod(0o755)
    git(path, "add", "--all")
    git(path, "commit", "--quiet", "-m", "source fixture")
    return path


def test_snapshot_excludes_old_objects_and_retains_exact_source(
    publisher, source, tmp_path
):
    old = git(source, "rev-parse", "HEAD^").decode().strip()
    result = publisher.prepare(source, tmp_path / "publication")
    snapshot = tmp_path / "publication/source"
    assert git(snapshot, "rev-list", "--all", "--count").strip() == b"1"
    assert b"private-owner@example.invalid" not in git(
        snapshot, "log", "--all", "--format=raw"
    )
    assert git(snapshot, "show", "HEAD:LICENSE") == git(source, "show", "HEAD:LICENSE")
    assert (snapshot / "tool.sh").stat().st_mode & 0o111
    assert (
        subprocess.run(
            ["git", "-C", str(snapshot), "cat-file", "-e", old], capture_output=True
        ).returncode
        != 0
    )
    assert result["excluded_contact_identities"] == 1
    assert (
        result["comparison"]["public_commit"]
        == json.loads(publisher.BASELINE.read_text())["public"]
    )
    assert "comparison" not in json.loads(
        (snapshot / "PUBLICATION_SOURCE.json").read_text()
    )
    assert (
        json.loads((snapshot / "PUBLICATION_SOURCE.json").read_text())["model_assets"]
        is False
    )
    clone = tmp_path / "from-bundle"
    subprocess.run(
        [
            "git",
            "-c",
            "init.defaultBranch=unrelated",
            "clone",
            "--quiet",
            str(tmp_path / "publication/source.bundle"),
            str(clone),
        ],
        check=True,
    )
    assert git(clone, "rev-parse", "HEAD").decode().strip() == result["snapshot_commit"]
    assert git(clone, "rev-list", "--all", "--count").strip() == b"1"


def test_snapshot_refuses_private_contact_in_current_content(
    publisher, source, tmp_path
):
    (source / "contact.txt").write_text("private-owner@example.invalid")
    git(source, "add", ".")
    git(source, "commit", "--quiet", "-m", "contact fixture")
    with pytest.raises(ValueError, match="historical contact identity"):
        publisher.prepare(source, tmp_path / "publication")


@pytest.mark.parametrize(
    "name",
    [
        "weights.gguf",
        "draft.safetensors",
        "capture.jsonl",
        ".env",
        ".env.production",
        "private.p8",
        ".agents/local.toml",
        "build/evidence.txt",
    ],
)
def test_snapshot_refuses_private_assets(publisher, source, tmp_path, name):
    path = source / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("generated private fixture")
    git(source, "add", "--force", ".")
    git(source, "commit", "--quiet", "-m", "asset fixture")
    with pytest.raises(ValueError, match="refuses this tracked path"):
        publisher.prepare(source, tmp_path / "publication")


def test_snapshot_refuses_symlinks(publisher, source, tmp_path):
    (source / "link").symlink_to("LICENSE")
    git(source, "add", ".")
    git(source, "commit", "--quiet", "-m", "link fixture")
    with pytest.raises(ValueError, match="refuses this tracked path"):
        publisher.prepare(source, tmp_path / "publication")


def test_export_attributes_cannot_omit_notices(publisher, source, tmp_path):
    (source / ".gitattributes").write_text("LICENSE export-ignore\n")
    git(source, "add", ".")
    git(source, "commit", "--quiet", "-m", "attribute fixture")
    with pytest.raises(ValueError, match="omitted a tracked source file"):
        publisher.prepare(source, tmp_path / "publication")


def test_snapshot_never_overwrites_existing_output(publisher, source, tmp_path):
    output = tmp_path / "publication"
    output.mkdir()
    (output / "keep").write_text("existing work")
    with pytest.raises(ValueError, match="must be new"):
        publisher.prepare(source, output)
    assert (output / "keep").read_text() == "existing work"


def test_snapshot_refuses_control_characters_in_paths(publisher, source, tmp_path):
    (source / "bad\npath.txt").write_text("generated path fixture")
    git(source, "add", ".")
    git(source, "commit", "--quiet", "-m", "path fixture")
    with pytest.raises(ValueError, match="refuses this tracked path"):
        publisher.prepare(source, tmp_path / "publication")


def test_git_attributes_cannot_change_notice_bytes(publisher, source, tmp_path):
    original = git(source, "rev-parse", "HEAD:LICENSE").decode().strip()
    (source / ".gitattributes").write_text("LICENSE text eol=lf\n")
    git(source, "add", ".gitattributes")
    git(source, "update-index", "--cacheinfo", f"100644,{original},LICENSE")
    git(source, "commit", "--quiet", "-m", "normalisation fixture")
    with pytest.raises(ValueError, match="Git changed a source or notice byte"):
        publisher.prepare(source, tmp_path / "publication")


@pytest.mark.parametrize("archive_attributes", [False, True])
def test_private_tools_and_workflow_are_absent_from_snapshot_and_bundle(
    publisher, source, tmp_path, archive_attributes
):
    names = [
        "AGENTS.md",
        ".agents/skills/ponytail/SKILL.md",
        ".agents/skills/ponytail/LICENSE",
        ".agents/skills/ponytail-review/SKILL.md",
        ".agents/skills/ponytail-review/LICENSE",
        "private/experiment-lab/receipt.json",
        "private/publication-base.json",
        ".github/workflows/private-lab.yml",
        "rust/crates/tokspur-server/examples/replay_failed_stream.rs",
    ]
    for name in names:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private-owner@example.invalid\nprivate fixture " + name)
    (source / "private-notes.txt").write_text("public path with a different name")
    public_example = Path("rust/crates/tokspur-server/examples/other.rs")
    (source / public_example).write_text("fn main() {}\n")
    if archive_attributes:
        (source / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())
    git(source, "add", ".")
    git(source, "commit", "--quiet", "-m", "private tools fixture")
    if archive_attributes:
        archive = git(source, "archive", "--format=tar", "HEAD")
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            assert set(names).isdisjoint(stream.getnames())
    private_blobs = [
        git(source, "rev-parse", "HEAD:" + name).decode().strip() for name in names
    ]
    publisher.prepare(source, tmp_path / "publication")
    snapshot = tmp_path / "publication/source"
    clone = tmp_path / "bundle-clone"
    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            str(tmp_path / "publication/source.bundle"),
            str(clone),
        ],
        check=True,
    )
    for tree in (snapshot, clone):
        assert not (tree / "private").exists()
        assert (tree / public_example).read_text() == "fn main() {}\n"
        assert (
            tree / "private-notes.txt"
        ).read_text() == "public path with a different name"
        for name, oid in zip(names, private_blobs, strict=True):
            assert not (tree / name).exists()
            assert (
                subprocess.run(
                    ["git", "-C", str(tree), "cat-file", "-e", oid], capture_output=True
                ).returncode
                != 0
            )


def test_public_change_blocks_snapshot_and_bundle(publisher, source, tmp_path):
    public = Path(publisher.PUBLIC_REPOSITORY)
    (public / "tool.sh").write_text("new public command")
    git(public, "add", "tool.sh")
    git(public, "commit", "-qm", "update command")
    output = tmp_path / "publication"
    with pytest.raises(ValueError, match=r"tool\.sh"):
        publisher.prepare(source, output)
    assert not output.exists()


@pytest.mark.parametrize("problem", ["older", "missing", "invalid"])
def test_export_requires_reviewed_private_sync(publisher, source, tmp_path, problem):
    revision = "HEAD"
    if problem == "older":
        revision = "HEAD^"
    elif problem == "missing":
        publisher.BASELINE.unlink()
    else:
        publisher.BASELINE.write_text('{"private": "HEAD", "public": "main"}')
    output = tmp_path / "publication"
    with pytest.raises(publisher.PublicationConflict, match="reviewed private sync"):
        publisher.prepare(source, output, revision=revision)
    assert not output.exists()
