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
    for script_name in (
        Path("setup.sh"),
        Path("run.sh"),
        Path("scripts/setup_foundry_local.sh"),
    ):
        script = ROOT / script_name
        assert script.is_file()
        assert script.stat().st_mode & 0o111


def test_streamlit_navigation_uses_explicit_branded_page_names():
    launcher = ROOT / "src/cy_scout/app/streamlit_app.py"
    run_script = (ROOT / "run.sh").read_text(encoding="utf-8")
    source = launcher.read_text(encoding="utf-8")

    assert launcher.is_file()
    assert '"analysis_page.py"' in source
    assert 'title="CY-Scout"' in source
    assert 'title="CICY Landscape"' in source
    assert "st.navigation([analysis_page, landscape_page]" in source
    assert 'export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"' in (
        run_script
    )
    assert "streamlit run src/cy_scout/app/streamlit_app.py" in run_script


def test_quick_start_prepares_optional_qwen3_4b_foundry_local():
    foundry_script = (ROOT / "scripts/setup_foundry_local.sh").read_text(
        encoding="utf-8"
    )
    setup_script = (ROOT / "setup.sh").read_text(encoding="utf-8")
    run_script = (ROOT / "run.sh").read_text(encoding="utf-8")
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    assert "brew tap microsoft/foundrylocal" in foundry_script
    assert "brew install foundrylocal" in foundry_script
    assert 'FOUNDRY_MODEL_ALIAS="${FOUNDRY_LOCAL_MODEL_ALIAS:-qwen3-4b}"' in (
        foundry_script
    )
    assert 'FOUNDRY_MODEL_DEVICE="GPU"' in foundry_script
    assert '--device "$FOUNDRY_MODEL_DEVICE"' in foundry_script
    assert 'foundry model download "$FOUNDRY_MODEL_ALIAS"' in foundry_script
    assert 'foundry model load "$FOUNDRY_MODEL_ALIAS"' in foundry_script
    assert "CY_SCOUT_SKIP_FOUNDRY_LOCAL" in foundry_script
    assert "CY_SCOUT_SKIP_RAG_BUILD" in foundry_script
    assert '"$PROJECT_DIR/.venv/bin/cy-scout" rag-status' in foundry_script
    assert '"$PROJECT_DIR/.venv/bin/cy-scout" rag-build' in foundry_script
    assert "Reusing the existing scientific RAG index." in foundry_script
    assert "deterministic explanations remain available" in foundry_script
    assert 'write_env_value "FOUNDRY_LOCAL_BASE_URL"' in foundry_script
    assert 'write_env_value "FOUNDRY_LOCAL_MODEL"' in foundry_script
    assert "./scripts/setup_foundry_local.sh" in setup_script
    assert "./scripts/setup_foundry_local.sh" in run_script
    assert 'export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"' in (
        setup_script
    )
    assert "FOUNDRY_LOCAL_MODEL=qwen3-4b" in env_example
    assert "FOUNDRY_LOCAL_MODEL_ALIAS=qwen3-4b" in env_example
