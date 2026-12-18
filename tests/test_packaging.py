"""Packaging invariants: the wheel must be installable from an index on its own.

Every build happens in an isolated copy of the sources under ``tmp_path`` so a
test run never leaves ``build/``, ``dist/`` or ``*.egg-info`` artifacts in the
repository working tree, and the wheel is built once per session.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pytest

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 floor
    # ``tomli`` backfills ``tomllib`` on 3.10 (declared in the ``test`` extra).
    tomllib = pytest.importorskip("tomli")


ROOT = Path(__file__).parents[1]

#: Sources copied into the throwaway build tree.  ``tests``/``scripts`` are
#: included even though they must not be packaged, so the wheel-content
#: assertions below actually prove they are excluded.
BUILD_INPUTS = ("pyproject.toml", "README.md", "worker_bee", "tests", "scripts")

#: ``license = "MIT"`` is a PEP 639 SPDX string, which setuptools only accepts
#: from 77.0 onwards.  The declared build floor must not be any lower.
MINIMUM_SETUPTOOLS = (77, 0)

#: Network-backed checks stay opt-in so the default suite is hermetic.
NETWORK_TESTS_ENV = "WORKER_BEE_NETWORK_TESTS"

requires_network = pytest.mark.skipif(
    os.environ.get(NETWORK_TESTS_ENV) != "1",
    reason=f"set {NETWORK_TESTS_ENV}=1 to resolve dependencies against a live index",
)


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _declared_requirement(distribution: str) -> str:
    """Return the pinned runtime requirement declared for ``distribution``."""
    for requirement in _pyproject()["project"]["dependencies"]:
        name = requirement.partition("==")[0].partition("[")[0].strip()
        if name == distribution:
            return requirement
    raise AssertionError(
        f"pyproject.toml does not declare a runtime dependency on {distribution}"
    )


def _pinned_version(requirement: str) -> str:
    """Return the concrete version from an ``name==X.Y.Z`` requirement.

    Deliberately not hard-coded: re-pinning ftl-reasons must not require a test
    edit, but the requirement must stay a fixed release (no ranges, no wildcards,
    no direct references) or installs stop being reproducible from an index.
    """
    _, separator, version = requirement.partition("==")
    assert separator == "==", f"{requirement} is not pinned to an exact version"
    assert re.fullmatch(r"\d+(\.\d+)+", version), f"{requirement} is not a concrete release"
    return version


def _requirement_floor(requirement: str) -> tuple[int, ...]:
    """Return the minimum version declared by a ``setuptools>=X.Y`` requirement.

    Deliberately tolerant of extras (``setuptools[core]>=77.0``) and of further
    specifiers (``setuptools>=77.0,<80``), since only the floor matters here.
    """
    match = re.search(r">=\s*(\d+(?:\.\d+)*)", requirement)
    assert match is not None, f"{requirement} declares no minimum version"
    return tuple(int(part) for part in match.group(1).split("."))


def _is_setuptools_requirement(requirement: str) -> bool:
    """True when ``requirement`` constrains the setuptools distribution."""
    pattern = r"setuptools\s*(\[[^\]]*\])?\s*([<>=!~;].*)?$"
    return re.match(pattern, requirement.strip()) is not None


def _setuptools_version() -> tuple[int, ...] | None:
    try:
        import setuptools
    except ModuleNotFoundError:
        return None
    release = setuptools.__version__.split("+")[0]
    parts = []
    for piece in release.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def _require_build_backend() -> None:
    """Skip with a reason when this interpreter cannot build the wheel at all."""
    version = _setuptools_version()
    if version is None:
        pytest.skip("setuptools is not installed in this environment")
    if version < MINIMUM_SETUPTOOLS:
        pytest.skip(
            f"setuptools {version} cannot read the PEP 639 license string declared "
            f"in pyproject.toml; {MINIMUM_SETUPTOOLS[0]}+ is required"
        )


@contextlib.contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


#: Top-level names a setuptools build would leave behind in the source tree.
BUILD_ARTIFACT_SUFFIX = ".egg-info"


def _build_artifacts() -> frozenset[str]:
    """Top-level build artifacts present in the repository working tree."""
    return frozenset(
        entry.name
        for entry in ROOT.iterdir()
        if entry.name in {"build", "dist"} or entry.name.endswith(BUILD_ARTIFACT_SUFFIX)
    )


@dataclass(frozen=True)
class WheelBuild:
    path: Path
    build_artifacts_before: frozenset[str]
    build_artifacts_after: frozenset[str]

    def metadata(self) -> str:
        with zipfile.ZipFile(self.path) as wheel:
            (metadata_name,) = [
                name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
            ]
            return wheel.read(metadata_name).decode()

    def top_level(self) -> set[str]:
        with zipfile.ZipFile(self.path) as wheel:
            return {name.split("/")[0] for name in wheel.namelist()}


@pytest.fixture(scope="session")
def build_tree(tmp_path_factory) -> Path:
    """A disposable copy of the sources, so builds never touch the repository."""
    tree = tmp_path_factory.mktemp("packaging-src")
    for entry in BUILD_INPUTS:
        source = ROOT / entry
        target = tree / entry
        # Optional inputs (``tests``/``scripts``) only exist to prove they are
        # excluded, so a repo layout change must not break the build fixtures.
        if not source.exists():
            continue
        if source.is_dir():
            shutil.copytree(
                source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        else:
            shutil.copy2(source, target)
    return tree


@pytest.fixture(scope="session")
def built_wheel(build_tree) -> WheelBuild:
    """Build the wheel once, outside the repository, and share the artifact."""
    _require_build_backend()
    import setuptools.build_meta as build_meta

    before = _build_artifacts()
    wheel_dir = build_tree / "dist"
    wheel_dir.mkdir(exist_ok=True)
    with _working_directory(build_tree):
        wheel_name = build_meta.build_wheel(str(wheel_dir))
    return WheelBuild(
        path=wheel_dir / wheel_name,
        build_artifacts_before=before,
        build_artifacts_after=_build_artifacts(),
    )


def test_optional_provider_extras_are_declared_in_project_metadata():
    optional = _pyproject()["project"]["optional-dependencies"]

    assert optional["api"] == ["anthropic>=0.40", "langchain-anthropic>=0.3"]
    assert optional["vertex"] == ["anthropic>=0.40", "langchain-google-vertexai>=2.0"]
    assert optional["langfuse"] == ["langfuse>=2.0"]


def test_ftl_reasons_is_a_plain_requirement_not_a_sibling_path():
    """ftl-reasons must resolve from an index so the wheel installs on its own."""
    config = _pyproject()

    requirement = _declared_requirement("ftl-reasons")
    _pinned_version(requirement)
    assert " @ " not in requirement
    assert "://" not in requirement
    assert "sources" not in config.get("tool", {}).get("uv", {})


def test_build_system_allows_the_declared_license_metadata():
    """The build floor must be able to parse ``license = "MIT"`` (PEP 639)."""
    (setuptools_requirement,) = [
        requirement
        for requirement in _pyproject()["build-system"]["requires"]
        if _is_setuptools_requirement(requirement)
    ]
    assert _requirement_floor(setuptools_requirement) >= MINIMUM_SETUPTOOLS


def test_test_extra_can_build_a_wheel_on_the_declared_python_floor():
    """The tests build in-process, so the test extra must carry the toolchain."""
    test_extra = [
        requirement.replace(" ", "")
        for requirement in _pyproject()["project"]["optional-dependencies"]["test"]
    ]

    assert "wheel" in test_extra
    assert any(requirement.startswith("setuptools>=") for requirement in test_extra)
    assert any(
        requirement.startswith("tomli;python_version") for requirement in test_extra
    )


def test_setuptools_packages_only_declares_worker_bee():
    """The wheel builds from an allowlist, so nothing else can leak in."""
    assert _pyproject()["tool"]["setuptools"]["packages"] == ["worker_bee"]


def test_wheel_packages_only_the_worker_bee_package(built_wheel):
    """ftl-reasons is its own distribution; it is a dependency, not wheel content."""
    top_level = built_wheel.top_level()

    assert "worker_bee" in top_level
    assert "tests" not in top_level
    assert "scripts" not in top_level
    assert "reasons" not in top_level
    assert "ftl_reasons" not in top_level


def test_wheel_build_leaves_the_repository_untouched(built_wheel):
    """Regression guard: building must not create build/, dist/ or *.egg-info."""
    assert built_wheel.build_artifacts_after == built_wheel.build_artifacts_before


def test_wheel_declares_ftl_reasons_as_an_install_time_requirement(built_wheel):
    """The installer resolves ftl-reasons itself, so it is a normal requirement."""
    requirement = _declared_requirement("ftl-reasons")
    name, _, pinned = requirement.partition("==")
    requirements = [
        line
        for line in built_wheel.metadata().splitlines()
        if line.startswith("Requires-Dist: ftl-reasons")
    ]

    assert requirements, "the wheel metadata declares no ftl-reasons requirement"
    (declared,) = requirements
    assert re.fullmatch(
        rf"Requires-Dist: {re.escape(name)}(\s*==\s*{re.escape(pinned)}|{re.escape(pinned)}).*",
        declared,
    ), declared
    assert " @ " not in declared
    assert "file://" not in declared


def test_guarded_provider_imports_are_declared_in_an_extra():
    """Every guarded third-party import in llm.py must be pinned by an extra."""
    project = _pyproject()["project"]
    declared = {
        requirement.split(">=")[0].split("==")[0].strip()
        for requirements in project["optional-dependencies"].values()
        for requirement in requirements
    }

    guarded = {"anthropic": "anthropic", "langchain_anthropic": "langchain-anthropic"}
    llm_source = (ROOT / "worker_bee" / "llm.py").read_text()
    for module, distribution in guarded.items():
        assert (
            f"import {module}" in llm_source
            or f"from {module}" in llm_source
            or f'"{module}"' in llm_source
        )
        assert distribution in declared, (
            f"{module} is imported by worker_bee/llm.py but {distribution} "
            "is not declared in any optional-dependencies group"
        )


def test_wheel_metadata_contains_provider_extra_requirements(build_tree, tmp_path):
    """Exercise setuptools' metadata generation, rather than a checked-in artifact."""
    _require_build_backend()
    import setuptools.build_meta as build_meta

    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    with _working_directory(build_tree):
        dist_info = Path(build_meta.prepare_metadata_for_build_wheel(str(metadata_dir)))
    metadata = (metadata_dir / dist_info / "METADATA").read_text(encoding="utf-8")

    assert 'Requires-Dist: anthropic>=0.40; extra == "api"' in metadata
    assert 'Requires-Dist: langchain-anthropic>=0.3; extra == "api"' in metadata
    assert 'Requires-Dist: anthropic>=0.40; extra == "vertex"' in metadata
    assert 'Requires-Dist: langchain-google-vertexai>=2.0; extra == "vertex"' in metadata
    assert 'Requires-Dist: langfuse>=2.0; extra == "langfuse"' in metadata


def test_wheel_pin_is_resolvable_without_network_access(built_wheel):
    """Hermetic half of the deployability check: the pin must be index-shaped.

    ``test_wheel_is_resolvable_from_an_index`` proves the pin really exists on a
    live index, but it is opt-in.  This runs by default and still catches the
    regressions that make a wheel uninstallable (a path/URL reference or a
    sibling-only source override).
    """
    requirement = _declared_requirement("ftl-reasons")
    # A concrete release: no ranges, no wildcards, no direct references.
    _pinned_version(requirement)
    assert " @ " not in requirement
    assert "://" not in requirement
    assert "file:" not in requirement
    assert "sources" not in _pyproject().get("tool", {}).get("uv", {})

    declared = [
        line
        for line in built_wheel.metadata().splitlines()
        if line.startswith("Requires-Dist: ftl-reasons")
    ]
    assert len(declared) == 1
    assert " @ " not in declared[0]
    assert "://" not in declared[0]


@requires_network
def test_wheel_is_resolvable_from_an_index(built_wheel, tmp_path):
    """End-to-end deployability: pip must resolve the pin from a live index.

    ``--dry-run`` resolves the whole dependency set without installing anything,
    so a wheel whose ``ftl-reasons`` pin is unpublished (or only satisfiable from
    a sibling checkout) fails here instead of only failing on a user's machine.
    """
    if importlib.util.find_spec("pip") is None:
        pytest.skip("pip is not installed in this environment")

    requirement = _declared_requirement("ftl-reasons")
    version = _pinned_version(requirement)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--no-cache-dir",
            "--no-input",
            str(built_wheel.path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    # pip reports the resolved distribution, so both parts must show up.
    assert "ftl-reasons" in output.lower().replace("_", "-")
    assert version in output
