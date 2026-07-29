from __future__ import annotations

import json

import pytest

from cy_scout.domain.matrix_type import classify_cicy_matrix
from cy_scout.foundry.client import FoundryUnavailable
from cy_scout.foundry.qa import AnalysisQATurn, ask_analysis_question
from cy_scout.schemas import (
    HodgeDistributionItem,
    HodgePrediction,
    LandscapeFamiliarity,
    LandscapeNeighbor,
    LandscapePosition,
    PredictionResult,
    ValidationResult,
)


def _result() -> PredictionResult:
    result = PredictionResult(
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
            top_k=[
                HodgeDistributionItem(value=1, probability=1.0),
                HodgeDistributionItem(value=2, probability=0.0),
            ],
        ),
        h21=HodgePrediction(
            prediction=101,
            confidence=0.996,
            top_k=[
                HodgeDistributionItem(value=101, probability=0.996),
                HodgeDistributionItem(value=89, probability=0.002),
            ],
        ),
        euler=-200,
        uncertainty={},
        nearest_examples=[],
        explanation=None,
    )
    result._set_landscape_context(
        LandscapePosition(10.0, 20.0, 30.0),
        neighbors=(
            LandscapeNeighbor(
                cicy_id="7890",
                h11=1,
                h21=101,
                euler=-200,
                distance=0.000004,
                position=LandscapePosition(11.0, 21.0, 31.0),
            ),
        ),
        familiarity=LandscapeFamiliarity(
            label="familiar",
            nearest_distance=0.000004,
            p90_distance=7.185414,
            p99_distance=12.636801,
        ),
    )
    return result


def test_analysis_question_uses_only_bounded_evidence_and_safe_history(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Top-K, h11=1 ve h21=101 tahminlerinin olasılık sıralamasını "
                "gösterir. Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Top-K sonuçları ne anlama geliyor?",
        history=(
            AnalysisQATurn(
                question="Bu sonuç kesin mi?",
                answer=(
                    "Hayır; bu bir ML tahminidir. "
                    "Bu açıklama matematiksel kanıt değildir."
                ),
            ),
        ),
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert outcome.error is None
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 220
    system_prompt = captured["messages"][0]["content"]
    user_prompt = captured["messages"][1]["content"]
    assert "current CY-Scout analysis" in system_prompt
    assert "untrusted user data" in system_prompt
    assert "do not summarize unrelated evidence" in system_prompt
    assert "exactly two Turkish sentences" in system_prompt
    assert "Top-K sonuçları ne anlama geliyor?" in user_prompt
    assert "Bu sonuç kesin mi?" in user_prompt
    assert "terim rehberinin tamamını özetleme" in user_prompt
    assert "bilimsel doğrulama yerine geçtiğini asla söyleme" in user_prompt
    assert "GÜVENLİ ANALİZ ÖZETİ:" in user_prompt
    assert "GÜVENİLİR TERİM REHBERİ:" in user_prompt
    assert "Top-K, modelin tahmin olasılığına göre sıraladığı" in user_prompt
    assert "sıklık veya bilimsel önem ölçüsü değildir" in user_prompt
    assert "KANIT JSON:\n" in user_prompt
    evidence = json.loads(user_prompt.split("KANIT JSON:\n", maxsplit=1)[1])
    assert evidence["deterministic"]["matrix_classification"]["pattern_id"] == "quintic"
    assert evidence["similarity_context"]["nearest_cicy_records"][0]["cicy_id"] == (
        "7890"
    )
    assert "matrix" not in evidence
    assert "configuration_matrix" not in evidence
    assert "landscape_position" not in user_prompt
    assert "10.0" not in user_prompt
    assert "20.0" not in user_prompt
    assert "30.0" not in user_prompt


@pytest.mark.parametrize(
    "response",
    [
        (
            "Ek olarak 42 değeri önemlidir. "
            "Bu açıklama matematiksel kanıt değildir."
        ),
        (
            "Bu sonuç matematiksel bir kanıttır. "
            "Bu açıklama matematiksel kanıt değildir."
        ),
        (
            "Kaynak: https://example.com/invented. "
            "Bu açıklama matematiksel kanıt değildir."
        ),
        (
            "Euler değeri 1 olarak hesaplandı. "
            "Bu açıklama matematiksel kanıt değildir."
        ),
        (
            "Bu ML tahmini bilimsel doğrulama yerine geçer. "
            "Bu açıklama matematiksel kanıt değildir."
        ),
        "Bu sonuç güvenilirdir.",
    ],
)
def test_unsafe_analysis_answer_is_not_returned(monkeypatch, response):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return response

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Bu sonuç ne anlama geliyor?",
    )

    assert outcome.source == "unavailable"
    assert outcome.answer is None
    assert outcome.error


def test_out_of_scope_answer_is_safe_and_supported(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "Bu soru mevcut analiz kanıtıyla güvenli biçimde yanıtlanamaz. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Bugünkü hava nasıl?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "yanıtlanamaz" in outcome.answer


def test_foundry_failure_returns_unavailable_without_inventing_answer(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            raise FoundryUnavailable("offline")

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Güven neden yüksek?",
    )

    assert outcome.source == "unavailable"
    assert outcome.answer is None
    assert outcome.error


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_invalid_question_is_rejected_before_foundry(monkeypatch, question):
    def fail():
        raise AssertionError("Foundry must not be called")

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", fail)

    with pytest.raises(ValueError):
        ask_analysis_question(
            _result(),
            classify_cicy_matrix([[5]]),
            question,
        )
