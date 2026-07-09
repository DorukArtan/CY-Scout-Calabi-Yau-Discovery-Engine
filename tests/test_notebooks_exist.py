import json
from pathlib import Path

REQUIRED_NOTEBOOKS = [
    "00_project_overview.ipynb",
    "01_data_exploration.ipynb",
    "02_colab_train_baseline_model.ipynb",
    "03_prediction_and_explanation_demo.ipynb",
    "04_error_analysis_colab.ipynb",
    "05_gnn_experiment_placeholder.ipynb",
]


def test_required_notebooks_exist():
    for notebook in REQUIRED_NOTEBOOKS:
        assert (Path("notebooks") / notebook).exists()


def test_colab_training_notebook_exists():
    assert Path("notebooks/02_colab_train_baseline_model.ipynb").exists()


def test_notebooks_are_valid_json_notebook_files():
    for notebook in REQUIRED_NOTEBOOKS:
        data = json.loads((Path("notebooks") / notebook).read_text(encoding="utf-8"))
        assert data["nbformat"] >= 4
        assert isinstance(data["cells"], list)
