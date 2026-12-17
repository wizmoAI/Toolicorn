"""The version to publish, from the version in pyproject.toml (set by hand: major / minor / patch).

    python .github/scripts/release_version.py dev            # next alpha: 0.2.0a1, 0.2.0a2, ...
    python .github/scripts/release_version.py test           # next release candidate: 0.2.0rc1, 0.2.0rc2, ...
    python .github/scripts/release_version.py main           # the release itself: 0.2.0
    python .github/scripts/release_version.py test --write   # also write the rc version into pyproject.toml

Prints version=... and publish=true|false (also into $GITHUB_OUTPUT on GitHub Actions). publish is false, with a
warning, when the version is already released on PyPI: set a new version in pyproject.toml to publish. --write is
for the release build only; nothing is committed.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import tomllib

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
INDEX = {
    "dev": "https://test.pypi.org/pypi/{name}/json",
    "test": "https://test.pypi.org/pypi/{name}/json",
    "main": "https://pypi.org/pypi/{name}/json",
}
SUFFIX = {"dev": "a", "test": "rc"}  # PEP 440 pre-releases: 0.2.0a1 < 0.2.0rc1 < 0.2.0
RELEASE = re.compile(r"\d+\.\d+\.\d+")
NOT_FOUND = 404
TIMEOUT = 30


def project(path: Path = PYPROJECT) -> tuple[str, str]:
    """(name, version) from pyproject.toml; the version must be MAJOR.MINOR.PATCH."""
    with path.open("rb") as f:
        meta = tomllib.load(f).get("project", {})
    name, version = meta.get("name"), meta.get("version")
    if not isinstance(name, str) or not isinstance(version, str):
        msg = f"{path}: [project] needs a name and a static version"
        raise SystemExit(msg)
    if not RELEASE.fullmatch(version):
        msg = f"{path}: version must be MAJOR.MINOR.PATCH, got {version!r}"
        raise SystemExit(msg)
    return name, version


def released(url: str) -> set[str]:
    """Versions on the index (empty if the project does not exist there yet)."""
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
            return set(json.load(response)["releases"])
    except urllib.error.HTTPError as e:
        if e.code == NOT_FOUND:
            return set()
        raise


def next_version(branch: str, version: str, on_test: set[str], on_pypi: set[str]) -> str | None:
    """The version to publish from this branch; None if the version is already released on PyPI."""
    if version in on_pypi:
        return None
    if branch == "main":
        return version
    suffix = SUFFIX[branch]
    numbers = [int(m.group(1)) for v in on_test if (m := re.fullmatch(re.escape(version) + suffix + r"(\d+)", v))]
    return f"{version}{suffix}{max(numbers, default=0) + 1}"


def write_version(path: Path, old: str, new: str) -> None:
    """Replace the version line of pyproject.toml (exactly one)."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf'^version = "{re.escape(old)}"$', re.MULTILINE)
    if len(pattern.findall(text)) != 1:
        msg = f"{path}: expected exactly one line 'version = \"{old}\"'"
        raise SystemExit(msg)
    path.write_text(pattern.sub(f'version = "{new}"', text), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Print (and write) the version to publish."""
    parser = argparse.ArgumentParser(description="the version to publish from a branch")
    parser.add_argument(
        "branch", choices=sorted(INDEX), help="dev: alpha on TestPyPI; test: release candidate on TestPyPI; main: PyPI"
    )
    parser.add_argument("--write", action="store_true", help="write the version into pyproject.toml")
    args = parser.parse_args(argv)
    name, version = project()
    on_pypi = released(INDEX["main"].format(name=name))
    on_test = released(INDEX[args.branch].format(name=name)) if args.branch in SUFFIX else set()
    out = next_version(args.branch, version, on_test, on_pypi)
    if out is None:
        print(f"::warning::{name} {version} is already on PyPI: set a new version in pyproject.toml to publish")
    elif args.write and out != version:
        write_version(PYPROJECT, version, out)
    lines = [f"version={out or version}", f"publish={'true' if out else 'false'}"]
    print("\n".join(lines))
    if os.environ.get("GITHUB_OUTPUT"):
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
