"""The release version: alphas on dev, release candidates on test, the version on main; nothing if on PyPI."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("tomllib")  # the release script runs on Python 3.11+


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "release_version.py"
    spec = importlib.util.spec_from_file_location("release_version", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rv = _script()


def test_release_candidates_count_up_per_version() -> None:
    assert rv.next_version("test", "0.2.0", set(), set()) == "0.2.0rc1"
    assert rv.next_version("test", "0.2.0", {"0.1.0rc1", "0.2.0rc1", "0.2.0rc2"}, {"0.1.0"}) == "0.2.0rc3"
    assert rv.next_version("test", "0.2.0", {"0.2.0rc9", "0.2.0rc10"}, set()) == "0.2.0rc11"


def test_alphas_count_up_per_version() -> None:
    assert rv.next_version("dev", "0.2.0", set(), set()) == "0.2.0a1"
    assert rv.next_version("dev", "0.2.0", {"0.2.0a1", "0.2.0a2", "0.2.0rc1"}, set()) == "0.2.0a3"
    assert rv.next_version("dev", "0.2.0", set(), {"0.2.0"}) is None


def test_main_publishes_a_version_once() -> None:
    assert rv.next_version("main", "0.2.0", set(), {"0.1.0"}) == "0.2.0"
    assert rv.next_version("main", "0.2.0", set(), {"0.2.0"}) is None
    assert rv.next_version("test", "0.2.0", set(), {"0.2.0"}) is None


def test_the_version_comes_from_pyproject(tmp_path: Path) -> None:
    name, version = rv.project()
    assert name == "toolicorn" and rv.RELEASE.fullmatch(version)
    bad = tmp_path / "pyproject.toml"
    bad.write_text('[project]\nname = "x"\nversion = "1.0"\n')
    with pytest.raises(SystemExit, match=r"MAJOR\.MINOR\.PATCH"):
        rv.project(bad)
    bad.write_text('[project]\nname = "x"\ndynamic = ["version"]\n')
    with pytest.raises(SystemExit, match="static version"):
        rv.project(bad)


def test_write_version_replaces_exactly_one_line(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text('[project]\nversion = "0.1.0"\n[tool.x]\nversion_note = "0.1.0"\n')
    rv.write_version(path, "0.1.0", "0.1.0rc1")
    assert path.read_text() == '[project]\nversion = "0.1.0rc1"\n[tool.x]\nversion_note = "0.1.0"\n'


def test_the_cli_needs_a_branch() -> None:
    with pytest.raises(SystemExit):
        rv.main([])
    with pytest.raises(SystemExit):
        rv.main(["feature"])
