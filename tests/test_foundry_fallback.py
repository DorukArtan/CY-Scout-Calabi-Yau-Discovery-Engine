from pathlib import Path

from cy_scout.foundry.explainer import explain_with_foundry_or_fallback
from cy_scout.models.predict import predict


def test_without_foundry_env_vars_uses_deterministic_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("FOUNDRY_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_LOCAL_MODEL", raising=False)
    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
        include_explanation=False,
    )

    explanation = explain_with_foundry_or_fallback(result)

    lowered = explanation.lower()
    assert "matematiksel kanit" in lowered or "matematiksel kanıt" in lowered
    assert "ML" in explanation


def test_foundry_fallback_does_not_crash(tmp_path: Path):
    result = predict(
        [[1, 1], [1, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert isinstance(result.explanation, str)
    assert result.explanation
