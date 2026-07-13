from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_production_data_directory_is_absent():
    assert not (ROOT / "data").exists()


def test_synthetic_fixture_lives_with_tests():
    fixture = ROOT / "tests" / "fixtures" / "sample_cicy.csv"
    assert fixture.is_file()
