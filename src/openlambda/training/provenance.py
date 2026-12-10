"""Git worktree fingerprinting for reproducible AFIL training records."""

import hashlib
import os
import subprocess
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_worktree(root: Path) -> dict:
    """Return a stable fingerprint of a Git worktree and its untracked files."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(root), *args])

    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True, check=False)
    head = revision.stdout.strip() if revision.returncode == 0 else None
    status = git("status", "--porcelain=v1", "-z", "--untracked-files=all")
    if head is None:
        patch = git("diff", "--binary", "--no-ext-diff", "--cached", "--") + git(
            "diff", "--binary", "--no-ext-diff", "--",
        )
    else:
        patch = git("diff", "--binary", "--no-ext-diff", head, "--")
    untracked = []
    for encoded in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if not encoded:
            continue
        name = os.fsdecode(encoded)
        path = root / name
        fingerprint = (
            hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
            if path.is_symlink()
            else file_sha256(path)
        )
        untracked.append({"path": name, "sha256": fingerprint})
    return {
        "head": head,
        "dirty": bool(status),
        "tracked_diff_sha256": hashlib.sha256(patch).hexdigest(),
        "untracked": untracked,
    }


__all__ = ["file_sha256", "git_worktree"]
