from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).parents[1]


def test_optional_provider_extras_are_declared_in_project_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    optional = project["optional-dependencies"]

    assert optional["api"] == ["langchain-anthropic>=0.3"]
    assert optional["vertex"] == ["langchain-google-vertexai>=2.0"]
    assert optional["langfuse"] == ["langfuse>=2.0"]


def test_test_extra_declares_every_imported_test_dependency():
    """Test-only imports must be installable from the `test` extra.

    `tests/test_notes_schema.py` validates `NOTE_RECORD_SCHEMA` with the real
    `jsonschema` implementation.  If it is not a declared test dependency the
    parity tests would silently disappear on a clean checkout.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    test_extra = project["optional-dependencies"]["test"]

    assert any(req.split(">")[0].split("=")[0] == "pytest" for req in test_extra)
    assert "jsonschema>=4" in test_extra


def test_wheel_metadata_contains_provider_extra_requirements(tmp_path, monkeypatch):
    """Exercise setuptools' metadata generation, rather than a checked-in artifact."""
    pytest.importorskip("setuptools")
    import setuptools.build_meta as build_meta

    monkeypatch.chdir(ROOT)
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    dist_info = Path(build_meta.prepare_metadata_for_build_wheel(str(metadata_dir)))
    metadata = (metadata_dir / dist_info / "METADATA").read_text()

    assert 'Requires-Dist: langchain-anthropic>=0.3; extra == "api"' in metadata
    assert 'Requires-Dist: langchain-google-vertexai>=2.0; extra == "vertex"' in metadata
    assert 'Requires-Dist: langfuse>=2.0; extra == "langfuse"' in metadata
