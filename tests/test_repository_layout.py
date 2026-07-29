import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LEGAL_FILES = {
    "LICENSE",
    "NOTICE",
    "AUTHORS.md",
    "CITATION.cff",
    "MODEL_LICENSE.md",
    "DATA_LICENSE.md",
    "MODEL_RELEASE.md",
}


def test_production_data_directory_is_absent():
    assert not (ROOT / "data").exists()


def test_synthetic_fixture_lives_with_tests():
    fixture = ROOT / "tests" / "fixtures" / "sample_cicy.csv"
    assert fixture.is_file()


def test_repository_includes_licensing_and_citation_files():
    assert LEGAL_FILES <= {path.name for path in ROOT.iterdir() if path.is_file()}


def test_project_metadata_identifies_license_and_author():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]

    assert project["license"] == "Apache-2.0"
    assert project["authors"] == [{"name": "Mehmet Doruk Artan"}]


def test_citation_identifies_project_and_primary_author():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert 'title: "CY-Scout"' in citation
    assert 'version: "0.1.0"' in citation
    assert 'given-names: "Mehmet Doruk"' in citation
    assert 'family-names: "Artan"' in citation
    assert "doi:" not in citation.lower()


def test_quick_start_scripts_are_executable():
    for script_name in ("setup.sh", "run.sh"):
        script = ROOT / script_name
        assert script.is_file()
        assert script.stat().st_mode & 0o111
