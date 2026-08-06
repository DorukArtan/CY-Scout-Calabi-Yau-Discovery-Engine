import json
from pathlib import Path

import pytest

from cy_scout.domain.matrix_type import classify_cicy_matrix
from cy_scout.explain.deterministic import build_deterministic_explanation
from cy_scout.foundry.client import (
    FoundryLocalClient,
    FoundryUnavailable,
    _final_answer_content,
)
from cy_scout.foundry.explainer import (
    explain_outcome_with_foundry_or_fallback,
    explain_with_foundry_or_fallback,
)
from cy_scout.models.predict import predict
from cy_scout.schemas import (
    HodgeDistributionItem,
    HodgePrediction,
    LandscapeFamiliarity,
    LandscapeNeighbor,
    LandscapePosition,
    PredictionResult,
    ValidationResult,
)


def _predicted_result() -> PredictionResult:
    return PredictionResult(
        valid=True,
        validation=ValidationResult(
            valid=True,
            matrix_shape=(1, 1),
            ambient_dimensions=[4],
            num_polynomials=1,
            complex_dimension=3,
        ),
        h11=HodgePrediction(
            prediction=1,
            confidence=1.0,
            top_k=[HodgeDistributionItem(value=1, probability=1.0)],
        ),
        h21=HodgePrediction(
            prediction=101,
            confidence=0.996,
            top_k=[HodgeDistributionItem(value=101, probability=0.996)],
        ),
        euler=-200,
        uncertainty={},
        explanation=None,
    )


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


def test_foundry_receives_only_bounded_evidence_and_reports_source(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.2, max_tokens=350):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Deterministik sınıflandırma Quintic desenini gösteriyor. "
                "ML modeli h11=1 ve h21=101 tahmin etti; Euler=-200. "
                "Bu bir ML tahminidir ve matematiksel kanıt değildir."
            )

    monkeypatch.setattr(
        "cy_scout.foundry.explainer.FoundryLocalClient",
        FakeClient,
    )
    outcome = explain_outcome_with_foundry_or_fallback(
        _predicted_result(),
        classify_cicy_matrix([[5]]),
    )

    assert outcome.source == "foundry_local"
    assert "Quintic" in outcome.text
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 350
    system_prompt = captured["messages"][0]["content"]
    user_prompt = captured["messages"][1]["content"]
    assert system_prompt.startswith("/no_think")
    assert "evidence-grounded science communicator" in system_prompt
    assert "If uncertain, stay close to the safe draft." in system_prompt
    assert "GÜVENLİ TASLAK:" in user_prompt
    assert "'h11=1'" in user_prompt
    assert "'h21=101'" in user_prompt
    assert "'Euler=-200'" in user_prompt
    assert "KANIT JSON:\n" in user_prompt
    evidence = json.loads(user_prompt.split("KANIT JSON:\n", maxsplit=1)[1])
    assert set(evidence) == {
        "contract_version",
        "deterministic",
        "ml_prediction",
        "similarity_context",
    }
    assert evidence["deterministic"]["matrix_classification"]["pattern_id"] == (
        "quintic"
    )
    assert "uncertainty" not in evidence
    assert "landscape_position" not in captured["messages"][1]["content"]
    assert "matrix" not in evidence
    assert "configuration_matrix" not in evidence
    assert "embedding" not in evidence


@pytest.mark.parametrize(
    "response",
    [
        (
            "Deterministik sınıflandırma Quintic desenini gösteriyor. "
            "ML modeli h11=1 ve h21=101 tahmin etti; Euler=-200 ve ek değer 42. "
            "Bu bir ML tahminidir ve matematiksel kanıt değildir."
        ),
        (
            "Deterministik sınıflandırma Quintic desenini gösteriyor. "
            "ML modeli h11=101 ve h21=1 tahmin etti; Euler=-200. "
            "Bu bir ML tahminidir ve matematiksel kanıt değildir."
        ),
        (
            "Deterministik sınıflandırma Quintic desenini gösteriyor. "
            "ML modeli h11=1 ve h21=101 tahmin etti; Euler=-200. "
            "Kaynak: https://example.com/invented. "
            "Bu bir ML tahminidir ve matematiksel kanıt değildir."
        ),
        (
            "Deterministik sınıflandırma Quintic matematiksel bir kanıttır. "
            "ML modeli h11=1 ve h21=101 tahmin etti; Euler=-200. "
            "Bu bir ML tahminidir ve matematiksel kanıt değildir."
        ),
    ],
)
def test_unsafe_foundry_output_is_rejected(monkeypatch, response):
    class FakeClient:
        def chat(self, messages, temperature=0.2, max_tokens=350):
            return response

    monkeypatch.setattr(
        "cy_scout.foundry.explainer.FoundryLocalClient",
        FakeClient,
    )
    outcome = explain_outcome_with_foundry_or_fallback(
        _predicted_result(),
        classify_cicy_matrix([[5]]),
    )

    assert outcome.source == "deterministic"
    assert "42" not in outcome.text
    assert "example.com" not in outcome.text
    assert "h11=101 ve h21=1" not in outcome.text


def test_safe_draft_with_landscape_numbers_is_accepted(monkeypatch):
    result = _predicted_result()
    result._set_landscape_context(
        LandscapePosition(1.0, 2.0, 3.0),
        neighbors=(
            LandscapeNeighbor(
                cicy_id="7890",
                h11=1,
                h21=101,
                euler=-200,
                distance=0.000004,
                position=LandscapePosition(4.0, 5.0, 6.0),
            ),
        ),
        familiarity=LandscapeFamiliarity(
            label="familiar",
            nearest_distance=0.000004,
            p90_distance=7.185414,
            p99_distance=12.636801,
        ),
    )
    classification = classify_cicy_matrix([[5]])
    safe_draft = build_deterministic_explanation(result, classification)

    class FakeClient:
        def chat(self, messages, temperature=0.2, max_tokens=350):
            return safe_draft

    monkeypatch.setattr(
        "cy_scout.foundry.explainer.FoundryLocalClient",
        FakeClient,
    )
    outcome = explain_outcome_with_foundry_or_fallback(result, classification)

    assert outcome.source == "foundry_local"
    assert outcome.text == safe_draft


def test_invalid_matrix_never_calls_foundry(monkeypatch, tmp_path: Path):
    def fail():
        raise AssertionError("Foundry must not be called for invalid matrices")

    monkeypatch.setattr(
        "cy_scout.foundry.explainer.FoundryLocalClient",
        fail,
    )
    result = predict(
        [[1, 1], [1, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert result.explanation_source == "deterministic"
    assert "doğrulama kontrollerinden geçmedi" in result.explanation


def test_prediction_records_private_fallback_source_and_matrix_type(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.delenv("FOUNDRY_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_LOCAL_MODEL", raising=False)

    result = predict(
        [[5]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert result.explanation_source == "deterministic"
    assert "Quintic" in result.explanation
    assert "explanation_source" not in result.model_dump()


def test_foundry_client_rejects_nonlocal_base_url():
    with pytest.raises(FoundryUnavailable, match="loopback"):
        FoundryLocalClient(
            base_url="https://api.example.com",
            model="example-model",
        )


def test_foundry_client_hides_qwen_thinking_block():
    content = "<think>Kanıtı değerlendir.</think>\n\nSon yanıt."

    assert _final_answer_content(content) == "Son yanıt."


def test_foundry_client_accepts_final_text_after_native_qwen_thinking_block():
    content = "<think>Kanıtı değerlendir.</think>\n\nSon yanıt."

    assert _final_answer_content(content, require_final_marker=True) == "Son yanıt."


def test_foundry_client_extracts_marked_final_answer_after_plaintext_thinking():
    content = "Internal reasoning that must stay hidden.\n\nSON_YANIT: Son yanıt."

    assert _final_answer_content(content, require_final_marker=True) == "Son yanıt."


def test_foundry_client_accepts_final_xml_marker_for_compatibility():
    content = "Internal reasoning.\n\n<final>Son yanıt.</final>"

    assert _final_answer_content(content, require_final_marker=True) == "Son yanıt."


def test_foundry_client_rejects_unmarked_plaintext_thinking_response():
    with pytest.raises(FoundryUnavailable, match="final-answer marker"):
        _final_answer_content(
            "Internal reasoning.\n\nSon yanıt.",
            require_final_marker=True,
        )


def test_foundry_client_rejects_incomplete_qwen_thinking_block():
    with pytest.raises(FoundryUnavailable, match="thinking block"):
        _final_answer_content("<think>Tamamlanmamış düşünme")


def test_foundry_client_defaults_to_qwen3_4b(monkeypatch):
    monkeypatch.setenv("FOUNDRY_LOCAL_BASE_URL", "http://127.0.0.1:5273")
    monkeypatch.delenv("FOUNDRY_LOCAL_MODEL", raising=False)

    client = FoundryLocalClient()

    assert client.model == "qwen3-4b"
