from pathlib import Path
import zipfile

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).parents[1]

RUNTIME_REQUIREMENT = "ftl-reasons==0.57.0"


def _build_wheel(tmp_path, monkeypatch) -> Path:
    """Build a real wheel so the assertions describe an actual artifact."""
    pytest.importorskip("wheel")
    import setuptools.build_meta as build_meta

    monkeypatch.chdir(ROOT)
    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    return wheel_dir / build_meta.build_wheel(str(wheel_dir))


def test_optional_provider_extras_are_declared_in_project_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    optional = project["optional-dependencies"]

    assert optional["api"] == ["langchain-anthropic>=0.3"]
    assert optional["vertex"] == ["langchain-google-vertexai>=2.0"]
    assert optional["langfuse"] == ["langfuse>=2.0"]


def test_test_extra_declares_every_imported_test_dependency():
    """Test-only imports must be installable from the `test` extra."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    test_extra = project["optional-dependencies"]["test"]

    assert any(req.split(">")[0].split("=")[0] == "pytest" for req in test_extra)
    assert "jsonschema>=4" in test_extra


def test_ftl_reasons_is_a_plain_requirement_not_a_sibling_path():
    """ftl-reasons must resolve from an index so the wheel installs on its own."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert RUNTIME_REQUIREMENT in config["project"]["dependencies"]
    assert "sources" not in config.get("tool", {}).get("uv", {})


def test_wheel_packages_only_the_worker_bee_package(tmp_path, monkeypatch):
    """ftl-reasons is its own distribution; it is a dependency, not wheel content."""
    wheel_path = _build_wheel(tmp_path, monkeypatch)

    with zipfile.ZipFile(wheel_path) as wheel:
        top_level = {name.split("/")[0] for name in wheel.namelist()}

    assert "worker_bee" in top_level
    assert "reasons" not in top_level
    assert "ftl_reasons" not in top_level


def test_wheel_declares_ftl_reasons_as_an_install_time_requirement(tmp_path, monkeypatch):
    """The installer resolves ftl-reasons itself, so it is a normal requirement."""
    wheel_path = _build_wheel(tmp_path, monkeypatch)

    with zipfile.ZipFile(wheel_path) as wheel:
        (metadata_name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = wheel.read(metadata_name).decode()

    requirements = [
        line for line in metadata.splitlines() if line.startswith("Requires-Dist: ftl-reasons")
    ]

    assert requirements == [f"Requires-Dist: {RUNTIME_REQUIREMENT}"]
    assert " @ " not in requirements[0]
    assert "file://" not in requirements[0]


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
