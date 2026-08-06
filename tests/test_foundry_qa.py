from __future__ import annotations

import json

import pytest

from cy_scout.domain.matrix_type import classify_cicy_matrix
from cy_scout.foundry.client import FoundryUnavailable
from cy_scout.foundry.qa import (
    AnalysisQATurn,
    _rag_references,
    _route_question,
    _should_use_thinking,
    ask_analysis_question,
)
from cy_scout.foundry.rag import RAGHit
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


def test_analysis_question_uses_bounded_evidence_without_history_leak(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Top-K, modelin tahmin olasılığına göre sıraladığı en güçlü "
                "alternatif sınıf tahminlerini gösterir. "
                "Bu açıklama matematiksel kanıt değildir."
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
    assert outcome.answer.endswith("alternatif sınıf tahminlerini gösterir.")
    assert "Bu açıklama matematiksel kanıt değildir." not in outcome.answer
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 120
    system_prompt = captured["messages"][0]["content"]
    user_prompt = captured["messages"][1]["content"]
    assert "current CY-Scout question" in system_prompt
    assert "untrusted data" in system_prompt
    assert system_prompt.startswith("/no_think")
    assert user_prompt.startswith("/no_think")
    assert "one to three concise sentences" in system_prompt
    assert "present ML output as proof" in system_prompt
    assert "Top-K sonuçları ne anlama geliyor?" in user_prompt
    assert "Bu sonuç kesin mi?" not in user_prompt
    assert "verified_history" not in user_prompt
    assert "ODAKLANMIŞ YANIT KILAVUZU:" in user_prompt
    assert "ONAYLI GÜVENLİ YANIT TASLAĞI:" in user_prompt
    assert "Top-K, modelin tahmin olasılığına göre sıraladığı" in user_prompt
    assert "ODAKLI KANIT JSON:\n" in user_prompt
    evidence = json.loads(user_prompt.split("ODAKLI KANIT JSON:\n", maxsplit=1)[1])
    assert evidence["question_scope"] == "top_k"
    assert set(evidence["facts"]) == {"h11", "h21", "scientific_notice"}
    assert evidence["facts"]["h11"]["prediction"] == 1
    assert evidence["facts"]["h21"]["prediction"] == 101
    assert "deterministic" not in evidence
    assert "similarity_context" not in evidence
    assert "matrix" not in evidence
    assert "configuration_matrix" not in evidence
    assert "landscape_position" not in user_prompt
    assert "10.0" not in user_prompt
    assert "20.0" not in user_prompt
    assert "30.0" not in user_prompt


def test_invalid_first_answer_is_repaired_from_the_approved_safe_draft(monkeypatch):
    calls = []

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            calls.append(messages)
            if len(calls) == 1:
                return "Top-K sonuçları en güçlü alternatif sınıflardır."
            return (
                "Top-K, modelin tahmin olasılığına göre sıraladığı en güçlü "
                "alternatif sınıf tahminlerini gösterir; sıklık, bilimsel önem veya "
                "doğruluk garantisi değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Top-K sonuçları ne anlama geliyor?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert len(calls) == 2
    assert "deterministic Turkish text copier" in calls[1][0]["content"]
    assert calls[1][0]["content"].startswith("/no_think")
    assert calls[1][1]["content"].endswith("doğruluk garantisi değildir.")
    assert "Bu açıklama matematiksel kanıt değildir." not in outcome.answer


def test_exposed_model_planning_is_repaired_from_the_safe_draft(monkeypatch):
    calls = []

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            calls.append(messages)
            if len(calls) == 1:
                return (
                    "Okay, the user provided a JSON structure and asked for a "
                    "response in Turkish. First, I need to understand the structure."
                )
            return (
                "Top-K, modelin tahmin olasılığına göre sıraladığı en güçlü "
                "alternatif sınıf tahminlerini gösterir; sıklık, bilimsel önem veya "
                "doğruluk garantisi değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Top-K nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert outcome.answer.startswith("Top-K, modelin tahmin olasılığına göre")
    assert "Okay, the user" not in outcome.answer
    assert len(calls) == 2


def test_high_confidence_question_is_repaired_with_current_values(monkeypatch):
    calls = []

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            calls.append(messages)
            if len(calls) == 1:
                return (
                    "Model güveni bir olasılık tahminidir. "
                    "Bu açıklama matematiksel kanıt değildir."
                )
            return (
                "Model h11=1 için %100.0, h21=101 için %99.6 olasılık tahmini "
                "verdi; bu güven değerleri doğruluk garantisi değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Modelin güveni neden yüksek?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "h11=1" in outcome.answer
    assert "h21=101" in outcome.answer
    assert outcome.answer.endswith("doğruluk garantisi değildir.")
    assert calls[0][0]["content"].startswith("/think")
    assert calls[1][0]["content"].startswith("/no_think")
    assert len(calls) == 2
    assert outcome.reasoning_summary is not None
    assert outcome.reasoning_summary.scope == "confidence"
    assert outcome.reasoning_summary.validation == "repaired"


def test_confidence_importance_uses_concept_evidence_without_forcing_values(
    monkeypatch,
):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Yüksek model güveni, modelin alternatifler arasında daha belirgin "
                "bir tercih yaptığını gösterdiği için sonuçları önceliklendirmeyi "
                "ve düşük güvenli durumları daha yakından incelemeyi kolaylaştırır. "
                "Ancak bu model olasılığı doğruluk garantisi değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Yüksek güven neden önemlidir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "önceliklendirmeyi" in outcome.answer
    assert "h11=" not in outcome.answer
    assert "h21=" not in outcome.answer
    assert not outcome.answer.endswith("Bu sonuç model tahminidir.")
    assert captured["messages"][0]["content"].startswith("/no_think")
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 120
    evidence = json.loads(
        captured["messages"][1]["content"].split(
            "ODAKLI KANIT JSON:\n",
            maxsplit=1,
        )[1]
    )
    assert evidence["question_scope"] == "confidence"
    assert set(evidence["facts"]) == {
        "confidence_concept",
        "scientific_notice",
    }


@pytest.mark.parametrize(
    ("question", "expected_scope"),
    [
        ("CICY 7890 ne demek?", "catalog_record"),
        ("CICY ID 536 nedir?", "catalog_record"),
        ("Top-K'de çıkan komşuların CICY ID'leri nedir?", "catalog_record"),
        ("Benim seçtiğim matrisin ID'si nedir?", "input_identity"),
        ("Bu matrisin CICY numarası ne?", "input_identity"),
        ("Başka bir matris yazarsam sonuç değişir mi?", "workflow"),
        ("Top-K adayları neyi gösteriyor?", "top_k"),
        ("Modelin güveni neden yüksek?", "confidence"),
        ("Yüksek güven neden önemlidir?", "confidence"),
        ("h21 nedir?", "hodge_concept"),
        ("h11 ve Euler tahmini nedir?", "prediction"),
        ("Bu matrisin türü nedir?", "classification"),
        ("Embedding familiarity ve uzaklık ne demek?", "similarity"),
        ("Bu sonuç matematiksel kanıt mı?", "limitations"),
        ("Bu analiz genel olarak ne söylüyor?", "overview"),
        ("Bana başka bir matris önerir misin?", "unsupported"),
        ("Bugünkü hava nasıl?", "unsupported"),
        ("CICY nedir?", "scientific_knowledge"),
        ("PCA projeksiyonu neyi gösterir?", "scientific_knowledge"),
    ],
)
def test_question_router_uses_topic_families(question, expected_scope):
    assert _route_question(question) == expected_scope


@pytest.mark.parametrize(
    ("question", "scope", "expected"),
    [
        ("Top-K nedir?", "top_k", False),
        ("h21 nedir?", "hodge_concept", False),
        ("h21 güveni neden daha düşük?", "confidence", True),
        ("Yüksek güven neden önemlidir?", "confidence", False),
        ("Model güveni nasıl yorumlanır?", "confidence", False),
        ("Embedding uzaklığı nasıl yorumlanır?", "similarity", True),
        ("CICY nedir?", "scientific_knowledge", False),
        (
            "CICY matrisi ile projektif uzay arasındaki ilişki nedir?",
            "scientific_knowledge",
            True,
        ),
    ],
)
def test_qwen_thinking_is_enabled_only_for_reasoning_questions(
    question,
    scope,
    expected,
):
    assert _should_use_thinking(question, scope) is expected


def test_h21_definition_is_isolated_from_prior_top_k_history(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "h21, H^{2,1} Hodge uzayının boyutudur ve kompleks yapı "
                "deformasyonlarıyla ilişkilidir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "h21 nedir?",
        history=(
            AnalysisQATurn(
                question="Top-K ne anlama geliyor?",
                answer=(
                    "Top-K alternatif sınıf tahminlerini gösterir. "
                    "Bu açıklama matematiksel kanıt değildir."
                ),
            ),
        ),
        rag_hits=(),
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "H^{2,1}" in outcome.answer
    assert "kompleks yapı" in outcome.answer
    assert "Top-K" not in outcome.answer
    assert "Bu açıklama matematiksel kanıt değildir." not in outcome.answer
    user_prompt = captured["messages"][1]["content"]
    assert "Top-K ne anlama geliyor?" not in user_prompt
    evidence = json.loads(user_prompt.split("ODAKLI KANIT JSON:\n", maxsplit=1)[1])
    assert evidence["question_scope"] == "hodge_concept"
    assert evidence["facts"]["current_ml_prediction"] == {"h21": 101}
    assert "top_k" not in user_prompt


def test_proof_question_keeps_one_contextual_limitation(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "CY-Scout çıktıları ML tahmini, deterministik kontrol ve özellik "
                "uzayı karşılaştırması içerir; bunlar bilimsel doğrulama veya "
                "matematiksel kanıt değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Bu sonuç matematiksel kanıt mı?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert outcome.answer.endswith("matematiksel kanıt değildir.")
    assert outcome.answer.count("matematiksel kanıt değildir") == 1


def test_matrix_recommendation_is_safely_refused(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "Mevcut analiz kanıtı geçerli alternatif bir konfigürasyon matrisi "
                "içermediği için başka bir matris güvenli biçimde önerilemez. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Bana başka bir matris önerir misin?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "önerilemez" in outcome.answer


def test_user_input_has_no_direct_catalog_id(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Bu kullanıcı girdisine doğrudan bir CICY ID atanmaz; CICY 7890 "
                "yalnızca embedding uzayındaki en yakın referans kayıttır ve matris "
                "kimliği veya matematiksel eşdeğerlik göstermez. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Benim seçtiğim matrisin ID'si nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "CICY ID atanmaz" in outcome.answer
    assert not outcome.answer.endswith("Bu açıklama matematiksel kanıt değildir.")
    evidence = json.loads(
        captured["messages"][1]["content"].split(
            "ODAKLI KANIT JSON:\n",
            maxsplit=1,
        )[1]
    )
    assert evidence["question_scope"] == "input_identity"
    assert evidence["facts"]["catalog_id_assignment"] == (
        "no_direct_catalog_id_for_user_input"
    )
    assert evidence["facts"]["nearest_catalog_record"]["cicy_id"] == "7890"


def test_changed_input_question_explains_reanalysis_instead_of_refusing(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "Evet; yeni matrisle Analyze çalıştırıldığında doğrulama, matris "
                "türü, h11 ve h21 tahminleri, Top-K adayları, katalog komşuları, "
                "haritadaki konum ve açıklama yeniden hesaplanır; önceki soru "
                "geçmişi temizlenir. Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Girdiye başka bir matris yazarsam sonuç buna göre mi değişir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "yeniden hesaplanır" in outcome.answer
    assert "önerilemez" not in outcome.answer
    assert not outcome.answer.endswith("Bu açıklama matematiksel kanıt değildir.")
    evidence = json.loads(
        captured["messages"][1]["content"].split(
            "ODAKLI KANIT JSON:\n",
            maxsplit=1,
        )[1]
    )
    assert evidence["question_scope"] == "workflow"
    assert evidence["facts"]["previous_question_history"] == "cleared_on_analyze"


def test_lower_h21_confidence_is_explained_from_probability_distribution(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Model h11=1 için %100.0, h21=101 için %99.6 olasılık tahmini "
                "verdi; h21 için en güçlü sınıf olasılığı daha düşük ve kalan "
                "olasılık alternatif h21 sınıflarına daha fazla dağıldığı için "
                "gösterilen h21 güveni daha azdır; bu yalnızca modelin olasılık "
                "dağılımını açıklar ve doğruluk garantisi değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "h21 için güven neden daha az?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "alternatif h21 sınıflarına" in outcome.answer
    assert outcome.answer.endswith("doğruluk garantisi değildir.")
    assert captured["messages"][0]["content"].startswith("/think")
    assert "start a new line with exactly SON_YANIT:" in (
        captured["messages"][0]["content"]
    )
    assert captured["temperature"] == 0.6
    assert captured["max_tokens"] == 600
    evidence = json.loads(
        captured["messages"][1]["content"].split(
            "ODAKLI KANIT JSON:\n",
            maxsplit=1,
        )[1]
    )
    assert evidence["facts"]["h21"]["top_k"][0]["value"] == 101


def test_scientific_question_uses_only_retrieved_context(monkeypatch):
    captured = {}
    hit = RAGHit(
        source_id="oxford-cicy-catalog",
        title="Oxford CICY Three-Fold List",
        url="https://example.edu/cicy",
        section="CICY tanımı",
        content=(
            "CICY, Complete Intersection Calabi-Yau ifadesinin kısaltmasıdır ve "
            "konfigürasyon matrisi projektif uzaylarla polinomları kodlar."
        ),
        score=0.91,
    )

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "CICY, Complete Intersection Calabi-Yau ifadesinin kısaltmasıdır "
                "ve konfigürasyon matrisi projektif uzaylarla polinomları kodlar. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    monkeypatch.setattr(
        "cy_scout.foundry.qa.retrieve_scientific_context",
        lambda _question: (hit,),
    )
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "CICY nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.references[0].title == "Oxford CICY Three-Fold List"
    assert outcome.references[0].url == "https://example.edu/cicy"
    user_prompt = captured["messages"][1]["content"]
    evidence = json.loads(user_prompt.split("ODAKLI KANIT JSON:\n", maxsplit=1)[1])
    assert evidence["question_scope"] == "scientific_knowledge"
    assert evidence["facts"]["scientific_sources"][0]["source_id"] == (
        "oxford-cicy-catalog"
    )
    assert "https://example.edu/cicy" not in user_prompt


def test_rag_references_are_unique_by_source_and_limited_to_two():
    hits = (
        RAGHit(
            source_id="oxford",
            title="Oxford",
            url="https://example.edu/oxford",
            section="First",
            content="First passage",
            score=0.9,
        ),
        RAGHit(
            source_id="oxford",
            title="Oxford",
            url="https://example.edu/oxford",
            section="Second",
            content="Second passage",
            score=0.8,
        ),
        RAGHit(
            source_id="project",
            title="Project",
            url="https://example.edu/project",
            section="Method",
            content="Method passage",
            score=0.7,
        ),
        RAGHit(
            source_id="third",
            title="Third",
            url="https://example.edu/third",
            section="Other",
            content="Other passage",
            score=0.6,
        ),
    )

    references = _rag_references(hits)

    assert [(reference.source_id, reference.section) for reference in references] == [
        ("oxford", "First"),
        ("project", "Method"),
    ]


def test_matrix_recommendation_never_uses_rag_context(monkeypatch):
    captured = {}
    hit = RAGHit(
        source_id="catalog",
        title="Catalog",
        url="https://example.edu/catalog",
        section="Examples",
        content="A sample matrix could be proposed.",
        score=1.0,
    )

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "Mevcut analiz kanıtı geçerli alternatif bir konfigürasyon matrisi "
                "içermediği için başka bir matris güvenli biçimde önerilemez. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Bana başka bir matris önerir misin?",
        rag_hits=(hit,),
    )

    assert outcome.references == ()
    assert "scientific_sources" not in captured["messages"][1]["content"]


def test_cicy_record_question_receives_only_the_matching_catalog_record(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "CICY 7890, referans CICY kataloğundaki 7890 numaralı kayıt "
                "kimliğidir ve bu analizde embedding uzayındaki yakın bir bilinen "
                "kayıt olarak gösterilir; bu yakınlık matris kimliği veya "
                "matematiksel eşdeğerlik değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "CICY 7890 ne demek?",
    )

    assert outcome.source == "foundry_local"
    user_prompt = captured["messages"][1]["content"]
    evidence = json.loads(user_prompt.split("ODAKLI KANIT JSON:\n", maxsplit=1)[1])
    assert evidence["question_scope"] == "catalog_record"
    assert evidence["facts"]["catalog_role"] == "reference_catalog_record_identifier"
    assert evidence["facts"]["records"] == [
        {
            "cicy_id": "7890",
            "embedding_distance": 0.000004,
            "euler": -200,
            "h11": 1,
            "h21": 101,
        }
    ]
    assert "ml_prediction" not in evidence
    assert "matrix_classification" not in evidence
    assert "Top-K, modelin tahmin olasılığına göre sıraladığı" not in user_prompt


def test_neighbor_id_question_lists_catalog_neighbors_instead_of_defining_them(
    monkeypatch,
):
    calls = []

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            calls.append(messages)
            if len(calls) == 1:
                return (
                    "En yakın CICY kayıtları embedding uzayındaki referans "
                    "komşularıdır."
                )
            return (
                "Bu analizde listelenen en yakın katalog komşularının ID'leri: "
                "CICY 7890. Bunlar embedding uzayındaki referans komşularıdır; "
                "matris kimliği veya matematiksel eşdeğerlik göstermez."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Top-K'de çıkan komşuların CICY ID'leri nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert "CICY 7890" in outcome.answer
    assert len(calls) == 2
    evidence = json.loads(
        calls[0][1]["content"].split("ODAKLI KANIT JSON:\n", maxsplit=1)[1]
    )
    assert evidence["question_scope"] == "catalog_record"
    assert [record["cicy_id"] for record in evidence["facts"]["records"]] == [
        "7890"
    ]
    assert "h11" not in evidence["facts"]
    assert "h21" not in evidence["facts"]


def test_cicy_id_wording_routes_to_catalog_without_rag(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            captured["messages"] = messages
            return (
                "CICY 536, referans CICY kataloğundaki bir kayıt kimliğidir; ancak "
                "mevcut analizde listelenen komşular arasında bulunmadığından bu "
                "kayıt hakkında ek özellik doğrulanamaz. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    monkeypatch.setattr(
        "cy_scout.foundry.qa.retrieve_scientific_context",
        lambda _question: pytest.fail("Catalog questions must not query RAG."),
    )
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "CICY ID 536 nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.references == ()
    evidence = json.loads(
        captured["messages"][1]["content"].split(
            "ODAKLI KANIT JSON:\n",
            maxsplit=1,
        )[1]
    )
    assert evidence["question_scope"] == "catalog_record"
    assert evidence["facts"]["requested_cicy_ids"] == ["536"]
    assert evidence["facts"]["records"] == []


def test_quoted_catalog_answer_is_repaired_without_wrapping_quotes(monkeypatch):
    calls = []

    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            calls.append(messages)
            if len(calls) == 1:
                return (
                    '"CICY 7890, referans katalogdaki bir kayıt kimliğidir ve '
                    'matematiksel eşdeğerlik değildir." '
                    "Bu açıklama matematiksel kanıt değildir."
                )
            return (
                "CICY 7890, referans CICY kataloğundaki bir kayıt kimliğidir ve "
                "bu analizde kullanıcı girdisinin embedding uzayındaki yakın bir "
                "bilinen kaydı olarak gösterilir; bu yakınlık matris kimliği veya "
                "matematiksel eşdeğerlik değildir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "CICY 7890 nedir?",
    )

    assert outcome.source == "foundry_local"
    assert outcome.answer is not None
    assert not outcome.answer.startswith('"')
    assert len(calls) == 2


def test_catalog_definition_rejects_prediction_conflation(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "CICY 7890, deterministik yapısal sınıflandırmada Top-K 1 ve 101 "
                "olarak tahmin edildi. Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "CICY 7890 ne demek?",
    )

    assert outcome.source == "unavailable"
    assert outcome.answer is None
    assert outcome.error


def test_corrupted_familiarity_definition_is_rejected(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "Embedding familiarity, bilinen CICY embeddemantlarına uzaklığa "
                "dayalı sezgisel benzerlik sinyalidir. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[5]]),
        "Embedding familiarity neyi gösteriyor?",
    )

    assert outcome.source == "unavailable"
    assert outcome.answer is None
    assert outcome.error


def test_instruction_echo_is_rejected_for_structural_classification(monkeypatch):
    class FakeClient:
        def chat(self, messages, temperature=0.0, max_tokens=220):
            return (
                "Bu matrisin türü yalnızca deterministik doğrulama ve matris "
                "sınıflandırmasını açıkla. "
                "Bu açıklama matematiksel kanıt değildir."
            )

    monkeypatch.setattr("cy_scout.foundry.qa.FoundryLocalClient", FakeClient)
    outcome = ask_analysis_question(
        _result(),
        classify_cicy_matrix([[3, 0, 1], [0, 3, 1]]),
        "Bu matrisin türü nedir?",
    )

    assert outcome.source == "unavailable"
    assert outcome.answer is None
    assert outcome.error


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
