# SPDX-License-Identifier: Apache-2.0
"""Check a fresh source snapshot against an independent public history."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_publication.py"
LOCK = "rust/tools/diff/chat-response/Cargo.lock"
COMPARISON = "native/third_party/omlx/LICENSE"
DUPLICATES = {
    "third_party/UNICODE-LICENSE.txt": "native/data/UNICODE-LICENSE.txt",
    "native/third_party/splash/LICENSE": "LICENSE",
}


def write_versions(repo, version):
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "tokspur"\nversion = "{version}"\n'
        '[tool.example]\nversion = "0.12.0"\n'
    )
    (repo / LOCK).write_text(
        'version = 4\n\n[[package]]\nname = "tokspur-text"\n'
        f'version = "{version}"\n\n'
        '[[package]]\nname = "tokspur-external"\nversion = "0.12.0"\n'
        'source = "registry+https://example.invalid/index"\n'
    )


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("publication", SCRIPT)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    env = {
        "PATH": os.environ["PATH"],
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
        "GIT_COMMITTER_NAME": "Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
    }

    def git(repo, *args):
        return publisher.git(repo, *args, env=env).decode().strip()

    def commit(repo, message):
        git(repo, "add", "--all")
        git(repo, "commit", "--quiet", "--allow-empty", "-m", message)
        return git(repo, "rev-parse", "HEAD")

    public, snapshot = tmp_path / "public", tmp_path / "snapshot"
    for repo in public, snapshot:
        (repo / LOCK).parent.mkdir(parents=True)
        git(repo, "init", "--quiet", "--initial-branch=main")
        (repo / "run.sh").write_text("#!/bin/sh\nexit 0\n")
        (repo / "README.md").write_text("Original\n")
        write_versions(repo, "0.12.0")
    base = commit(public, "reviewed public source")
    monkeypatch.setattr(publisher, "PUBLIC_REPOSITORY", str(public))

    def check(*, rewritten=False, reviewed=base):
        if rewritten:
            git(public, "branch", "-m", "old-public")
            git(public, "checkout", "--orphan", "main")
        tip = commit(public, "public changes")
        commit(snapshot, "independent publication snapshot")
        result = publisher.check_public(snapshot, env=env, reviewed=reviewed)
        assert result["public_commit"] == tip
        return result

    return public, snapshot, check, publisher


def test_private_edits_and_additions(comparison):
    _, snapshot, check, _ = comparison
    (snapshot / "README.md").write_text("Revised privately\n")
    (snapshot / "new.cpp").write_text("int value;\n")
    assert check()["private_changes"] == ["README.md", "new.cpp"]


@pytest.mark.parametrize("change", ["edit", "both", "add", "delete", "rename", "mode"])
def test_public_changes_must_survive(comparison, change):
    public, snapshot, check, _ = comparison
    original = public / "README.md"
    if change in {"edit", "both"}:
        original.write_text("Public correction\n")
        if change == "both":
            (snapshot / "README.md").write_text("Different private correction\n")
    elif change == "add":
        (public / "NOTICE").write_text("New attribution\n")
    elif change == "delete":
        original.unlink()
    elif change == "rename":
        original.rename(public / "GUIDE.md")
    else:
        (public / "run.sh").chmod(0o755)
    with pytest.raises(ValueError):
        check()


def test_unchanged_public_file_must_survive(comparison):
    _, snapshot, check, _ = comparison
    (snapshot / "README.md").unlink()
    with pytest.raises(ValueError):
        check()


@pytest.fixture
def licence_removals(comparison):
    public, snapshot, check, publisher = comparison
    files = {COMPARISON: b"Comparison licence fixture\n"}
    for old, retained in DUPLICATES.items():
        files[old] = files[retained] = (SCRIPT.parents[1] / retained).read_bytes()
    for repo in public, snapshot:
        for name, data in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    reviewed = check()["public_commit"]
    publisher.LICENCE_REVIEW = reviewed
    # The public snapshot only needs a fixture for the retired comparison.
    blob = publisher.git(public, "rev-parse", "HEAD:" + COMPARISON).decode().strip()
    publisher.LICENCE_REMOVALS[COMPARISON] = (blob, None)
    for name in (COMPARISON, *DUPLICATES):
        (snapshot / name).unlink()
    return public, snapshot, lambda: check(reviewed=reviewed), publisher


def test_reviewed_licence_removals_are_private_changes(licence_removals):
    _, _, check, _ = licence_removals
    assert check()["private_changes"] == sorted([COMPARISON, *DUPLICATES])


@pytest.mark.parametrize("name", [COMPARISON, *DUPLICATES])
@pytest.mark.parametrize("change", ["correction", "mode", "wrong pin"])
def test_licence_removals_require_the_reviewed_blob(licence_removals, name, change):
    public, _, check, publisher = licence_removals
    if change == "correction":
        (public / name).write_text("Corrected licence\n")
    elif change == "mode":
        (public / name).chmod(0o755)
    else:
        _, retained = publisher.LICENCE_REMOVALS[name]
        publisher.LICENCE_REMOVALS[name] = ("0" * 40, retained)
    with pytest.raises(publisher.PublicationConflict, match=name):
        check()


def test_licence_removals_expire_at_the_next_review(licence_removals):
    _, _, check, publisher = licence_removals
    publisher.LICENCE_REVIEW = "0" * 40
    with pytest.raises(publisher.PublicationConflict, match=COMPARISON):
        check()


@pytest.mark.parametrize("name", DUPLICATES)
def test_retained_licence_must_match_removed_copy(licence_removals, name):
    _, snapshot, check, publisher = licence_removals
    (snapshot / DUPLICATES[name]).write_text("Different terms\n")
    with pytest.raises(publisher.PublicationConflict, match=name):
        check()


def test_absorbed_public_edits(comparison):
    public, snapshot, check, _ = comparison
    for repo in public, snapshot:
        (repo / "README.md").write_text("Public correction\n")
        (repo / "run.sh").chmod(0o755)
    check()


def test_release_versions_can_differ(comparison):
    public, _, check, _ = comparison
    write_versions(public, "1.1.0")
    assert check()["version_only"] == ["pyproject.toml", LOCK]


@pytest.mark.parametrize("filename", ["pyproject.toml", LOCK])
@pytest.mark.parametrize("change", ["unrelated version", "package name"])
def test_release_exceptions_are_narrow(comparison, filename, change):
    public, _, check, _ = comparison
    write_versions(public, "1.1.0")
    file = public / filename
    if change == "unrelated version":
        file.write_text(file.read_text().replace('"0.12.0"', '"1.1.0"'))
    else:
        file.write_text(
            file.read_text().replace('name = "tokspur', 'name = "changed', 1)
        )
    with pytest.raises(ValueError):
        check()


def test_rewritten_public_branch(comparison):
    _, _, check, _ = comparison
    with pytest.raises(ValueError):
        check(rewritten=True)


def test_missing_public_baseline(comparison):
    _, _, check, publisher = comparison
    with pytest.raises(publisher.PublicationConflict):
        check(reviewed="a" * 40)


def test_unavailable_public_remote(comparison):
    public, _, check, publisher = comparison
    publisher.PUBLIC_REPOSITORY = str(public.with_name("unavailable"))
    with pytest.raises(publisher.PublicationConflict):
        check()


def test_public_main_moves_during_comparison(comparison, monkeypatch):
    _, _, check, publisher = comparison
    git = publisher.git

    def advance(repo, command, *args, **kwargs):
        if command == "ls-remote":
            return b"0" * 40 + b"\trefs/heads/main\n"
        return git(repo, command, *args, **kwargs)

    monkeypatch.setattr(publisher, "git", advance)
    with pytest.raises(publisher.PublicationConflict, match="moved"):
        check()


def test_missing_version_is_not_a_version_exception(comparison):
    public, _, check, publisher = comparison
    (public / "pyproject.toml").write_text("[project]\n")
    with pytest.raises(publisher.PublicationConflict, match="pyproject"):
        check()
