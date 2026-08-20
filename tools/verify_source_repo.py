#!/usr/bin/env python3
"""Fail if generated CFD/result material or local paths enter this repository."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
APPROVED_LARGE = {
    Path("workflows/aoa_sweep/case_template/constant/triSurface/c608.stl"):
        "12733fe9480513035b7ef4129b0d46cbe274155e37a6b1619425b7a7de5adf5b",
    Path("workflows/rans_065/case/constant/triSurface/c608_source_metric.stl"):
        "12733fe9480513035b7ef4129b0d46cbe274155e37a6b1619425b7a7de5adf5b",
}
FORBIDDEN_SUFFIXES = {".pyc", ".png", ".svg", ".html", ".vtk", ".vtp", ".obj", ".emesh"}
FORBIDDEN_DIRS = {
    "__pycache__", ".pytest_cache", ".idea", "build", "dist",
    "postProcessing", "results", "figures",
}
LOCAL_TEXT = (
    re.compile(rb"/Users/"),
    re.compile(rb"/opt/anaconda3"),
    re.compile(rb"/Applications/"),
    re.compile(rb"transfer[.]internal"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    problems: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        if path.is_dir():
            if any(
                part in FORBIDDEN_DIRS
                or part.endswith(".egg-info")
                or re.fullmatch(r"processor\d+", part)
                for part in relative.parts
            ):
                # Empty ignored placeholders are not publication content.
                if any(path.iterdir()):
                    problems.append(f"generated directory present: {relative}")
            continue
        if path.is_symlink():
            problems.append(f"symlink not permitted in release tree: {relative}")
            continue

        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_SUFFIXES:
            problems.append(f"generated file type present: {relative}")
        if path.name in {"case.foam", "case.Foam", ".DS_Store"}:
            problems.append(f"generated marker present: {relative}")
        if path.stat().st_size > 5 * 1024 * 1024 and relative not in APPROVED_LARGE:
            problems.append(f"unapproved file over 5 MiB: {relative}")

        rans_case = Path("workflows/rans_065/case")
        if relative.is_relative_to(rans_case) and len(relative.parts) > len(rans_case.parts):
            first = relative.parts[len(rans_case.parts)]
            if first not in {"0", "constant", "system"}:
                problems.append(f"RANS solution-time content present: {relative}")

        if relative in APPROVED_LARGE:
            actual = sha256(path)
            if actual != APPROVED_LARGE[relative]:
                problems.append(f"approved geometry hash changed: {relative} ({actual})")
            continue

        if relative == Path("tools/verify_source_repo.py"):
            continue

        data = path.read_bytes()
        for pattern in LOCAL_TEXT:
            if pattern.search(data):
                problems.append(f"local path, host, key, or secret pattern in: {relative}")
                break

    for relative, expected in APPROVED_LARGE.items():
        if not (ROOT / relative).is_file():
            problems.append(f"approved geometry missing: {relative}")

    if problems:
        print("Source-only verification FAILED:", file=sys.stderr)
        for problem in sorted(set(problems)):
            print(f"- {problem}", file=sys.stderr)
        return 1
    print("Source-only verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
