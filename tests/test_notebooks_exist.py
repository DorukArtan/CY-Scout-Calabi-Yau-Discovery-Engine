import json
from pathlib import Path

NOTEBOOK_DIR = Path("notebooks")
NOTEBOOK_PATH = NOTEBOOK_DIR / "cy_scout_colab_training.ipynb"


def _notebook_source() -> str:
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    chunks = []
    for cell in data["cells"]:
        source = cell.get("source", [])
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def test_exactly_one_standalone_notebook_exists():
    notebooks = sorted(path.name for path in NOTEBOOK_DIR.glob("*.ipynb"))
    assert notebooks == ["cy_scout_colab_training.ipynb"]


def test_standalone_notebook_is_valid_json():
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data["nbformat"] >= 4
    assert isinstance(data["cells"], list)


def test_notebook_has_drive_data_and_export_contract():
    source = _notebook_source()
    required = [
        "drive.mount",
        "ZIP_PATH",
        "OUTPUT_DIR",
        "cicy3folds_ml_clean_7868.jsonl",
        "cy_scout_model_bundle.joblib",
        "metrics.json",
        "split_manifest.json",
        "redun",
        '"artifact_version": 2',
        '"artifact_type": "cy_scout_landscape_extra_trees"',
        "StandardScaler",
        "PCA(n_components=3)",
        "reference_features_scaled",
        "reference_coordinates_3d",
        "neighbor_distance_quantiles",
        "reference_records",
        "library_versions",
    ]
    for marker in required:
        assert marker in source


def test_notebook_does_not_clone_or_install_cy_scout():
    source = _notebook_source().lower()
    forbidden = ["git clone", "github.com", "pip install -e", "pip install cy-scout"]
    for marker in forbidden:
        assert marker not in source
