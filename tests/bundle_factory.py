import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from cy_scout.data.loader import load_fixture_dataset
from cy_scout.features.tabular import TabularFeatureExtractor


def write_test_bundle(path: Path) -> Path:
    records = load_fixture_dataset()
    extractor = TabularFeatureExtractor().fit(records["matrix"].tolist())
    features = extractor.transform(records["matrix"].tolist())

    h11_model = ExtraTreesClassifier(n_estimators=20, random_state=42).fit(
        features, records["h11"].astype(int)
    )
    h21_model = ExtraTreesClassifier(n_estimators=20, random_state=42).fit(
        features, records["h21"].astype(int)
    )

    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features).astype(np.float32)
    pca = PCA(n_components=3).fit(scaled)
    coordinates = pca.transform(scaled).astype(np.float32)
    nearest = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(scaled)
    self_distances = nearest.kneighbors(scaled)[0][:, 1]

    reference_records = [
        {
            "cicy_id": str(row.cicy_id),
            "matrix_shape": tuple(np.asarray(row.matrix).shape),
            "h11": int(row.h11),
            "h21": int(row.h21),
            "euler": int(row.euler),
        }
        for row in records.itertuples(index=False)
    ]
    payload = {
        "artifact_version": 2,
        "artifact_type": "cy_scout_landscape_extra_trees",
        "dataset_sha256": "synthetic-test-fixture",
        "archive_member": "tests/fixtures/sample_cicy.csv",
        "random_seed": 42,
        "library_versions": {
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "feature_spec": extractor.to_spec(),
        "h11_model": h11_model,
        "h21_model": h21_model,
        "landscape_scaler": scaler,
        "landscape_pca": pca,
        "reference_features_scaled": scaled,
        "reference_coordinates_3d": coordinates,
        "reference_records": reference_records,
        "neighbor_distance_quantiles": {
            "p90": float(np.quantile(self_distances, 0.90)),
            "p99": float(np.quantile(self_distances, 0.99)),
        },
        "evaluation_summary": {"fixture": True},
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path


def read_test_bundle(path: Path) -> dict:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Setting the shape on a NumPy array has been deprecated",
            category=DeprecationWarning,
            module=r"joblib\.numpy_pickle",
        )
        return joblib.load(path)
