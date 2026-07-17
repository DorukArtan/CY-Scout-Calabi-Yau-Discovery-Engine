import ast
import json
from pathlib import Path

NOTEBOOK_DIR = Path("notebooks")
NOTEBOOK_PATH = NOTEBOOK_DIR / "cy_scout_colab_training.ipynb"


def _notebook_data() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _notebook_source() -> str:
    data = _notebook_data()
    chunks = []
    for cell in data["cells"]:
        source = cell.get("source", [])
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def test_exactly_one_standalone_notebook_exists():
    notebooks = sorted(path.name for path in NOTEBOOK_DIR.glob("*.ipynb"))
    assert notebooks == ["cy_scout_colab_training.ipynb"]


def test_standalone_notebook_is_valid_json():
    data = _notebook_data()
    assert data["nbformat"] >= 4
    assert isinstance(data["cells"], list)


def test_standalone_notebook_python_cells_parse():
    for index, cell in enumerate(_notebook_data()["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        source_text = "".join(source) if isinstance(source, list) else source
        python_source = "\n".join(
            line for line in source_text.splitlines() if not line.lstrip().startswith(("%", "!"))
        )
        ast.parse(python_source, filename=f"notebook-cell-{index}")


def test_notebook_has_v3_data_and_split_contract():
    source = _notebook_source()
    required = [
        "drive.mount",
        "ZIP_PATH",
        "OUTPUT_DIR",
        "cicy3folds_ml_clean_7868.jsonl",
        "build_redundancy_groups",
        "make_group_safe_split",
        "group_id",
    ]
    for marker in required:
        assert marker in source


def test_notebook_propagates_group_ids_to_reference_frame():
    source = _notebook_source()
    propagation = 'records_df["group_id"] = records_df["id"].map(reference_group_by_id)'
    landscape_use = 'reference_group_ids = records_df["group_id"]'

    assert propagation in source
    assert source.index(propagation) < source.index(landscape_use)


def test_notebook_has_hybrid_training_contract():
    source = _notebook_source()
    required = [
        "transform_structural_matrices",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
        "class BipartiteCICYNet",
        "torch.optim.AdamW",
        "permutation_invariance",
    ]
    for marker in required:
        assert marker in source


def test_notebook_locks_validation_winner_before_test():
    source = _notebook_source()
    lock_position = source.index("winner_locked = True")
    test_position = source.index('evaluate_split("test"')
    assert lock_position < test_position


def test_notebook_has_v4_landscape_and_export_contract():
    source = _notebook_source()
    required = [
        "cy_scout_model_bundle_v4.zip",
        "metrics_v4.json",
        "split_manifest_v4.json",
        '"artifact_version": 4',
        "reference_embeddings",
        "reference_coordinates_3d",
        "different_group_neighbor_quantiles",
        "member_checksums",
    ]
    for marker in required:
        assert marker in source


def test_notebook_does_not_clone_or_install_cy_scout():
    source = _notebook_source().lower()
    forbidden = ["git clone", "github.com", "pip install -e", "pip install cy-scout"]
    for marker in forbidden:
        assert marker not in source
