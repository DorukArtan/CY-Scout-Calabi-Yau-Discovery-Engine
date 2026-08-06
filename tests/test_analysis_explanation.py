from cy_scout.app.analysis_explanation import (
    FAMILIARITY_LABELS,
    build_explanation_sections,
)
from cy_scout.domain.matrix_type import classify_cicy_matrix
from cy_scout.schemas import (
    HodgeDistributionItem,
    HodgePrediction,
    LandscapeFamiliarity,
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
            confidence=0.91,
            top_k=[HodgeDistributionItem(value=1, probability=0.91)],
        ),
        h21=HodgePrediction(
            prediction=101,
            confidence=0.82,
            top_k=[HodgeDistributionItem(value=101, probability=0.82)],
        ),
        euler=-200,
        uncertainty={},
        explanation="Yoğun teknik açıklama.",
    )
    result._set_landscape_context(
        LandscapePosition(1.0, 2.0, 3.0),
        familiarity=LandscapeFamiliarity(
            label="edge",
            nearest_distance=7.5,
            p90_distance=7.1,
            p99_distance=12.6,
        ),
    )
    return result


def test_explanation_sections_separate_summary_structure_familiarity_and_boundary():
    sections = build_explanation_sections(
        _result(),
        classify_cicy_matrix([[5]]),
    )

    assert [section.section_id for section in sections] == [
        "summary",
        "structure",
        "familiarity",
        "boundary",
    ]
    assert "h11=1" in sections[0].body
    assert "Euler karakteristiği -200" in sections[0].body
    assert "Quintic" in sections[1].body
    assert "Referans sınırında" in sections[2].body
    assert "matematiksel kanıt değildir" in sections[3].body


def test_all_familiarity_labels_have_turkish_ui_copy():
    assert FAMILIARITY_LABELS == {
        "familiar": "Referanslara yakın",
        "edge": "Referans sınırında",
        "outside": "Referans dağılımı dışında",
    }
