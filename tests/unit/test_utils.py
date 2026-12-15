import pytest

from shared.utils import normalize_tooth_id


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", "01"), ("01", "01"), ("32", "32"), ("9", "09")],
)
def test_normalize_tooth_id_valid(value: str, expected: str) -> None:
    assert normalize_tooth_id(value) == expected


@pytest.mark.parametrize("value", ["0", "33", "-1", "abc"])
def test_normalize_tooth_id_invalid(value: str) -> None:
    with pytest.raises(Exception):
        normalize_tooth_id(value)
