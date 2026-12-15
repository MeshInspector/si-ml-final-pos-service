import io
import json
import zipfile

import pytest

from shared.errors import ZipValidationError
from shared.zip_validation import parse_xyz_text_strict

from app.zip_validation import validate_input_zip


def _xyz(count: int = 1024) -> str:
    return "\n".join(["0.1 0.2 0.3"] * count)


def _zip_bytes(with_extra_cloud: bool = False, points: int = 1024, zero_vectors: bool = False) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "bases.json",
            json.dumps(
                {
                    "1": {
                        "buccal": {"x": 0, "y": 0, "z": 0} if zero_vectors else {"x": 0.1, "y": 0.2, "z": 0.3},
                        "occlusal": {"x": 0, "y": 0, "z": 0} if zero_vectors else {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 0, "y": 0, "z": 0} if zero_vectors else {"x": 2, "y": 2, "z": 2},
                    }
                }
            ),
        )
        archive.writestr("Crown_01.xyz", _xyz(points))
        if with_extra_cloud:
            archive.writestr("Crown_02.xyz", _xyz())
    return data.getvalue()


def test_parse_xyz_exactly_1024_points() -> None:
    assert parse_xyz_text_strict(_xyz(), "01") == 1024


def test_validate_zip_success() -> None:
    # Full 01..32 set is not required: single declared tooth is valid.
    parsed = validate_input_zip(_zip_bytes(), max_upload_bytes=1024 * 1024)
    assert parsed.parsed.tooth_ids == ["01"]


def test_validate_zip_extra_cloud_fails() -> None:
    with pytest.raises(ZipValidationError):
        validate_input_zip(_zip_bytes(with_extra_cloud=True), max_upload_bytes=1024 * 1024)


def test_validate_zip_disallowed_root_file_fails() -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "bases.json",
            json.dumps(
                {
                    "1": {
                        "buccal": {"x": 0.1, "y": 0.2, "z": 0.3},
                        "occlusal": {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 2, "y": 2, "z": 2},
                    }
                }
            ),
        )
        archive.writestr("Crown_01.xyz", _xyz())
        archive.writestr("readme.txt", b"extra")
    with pytest.raises(ZipValidationError):
        validate_input_zip(data.getvalue(), max_upload_bytes=1024 * 1024)


def test_validate_zip_wrong_point_count_fails() -> None:
    with pytest.raises(ZipValidationError):
        validate_input_zip(_zip_bytes(points=1023), max_upload_bytes=1024 * 1024)


def test_validate_zip_zero_vectors_fail() -> None:
    with pytest.raises(ZipValidationError):
        validate_input_zip(_zip_bytes(zero_vectors=True), max_upload_bytes=1024 * 1024)


def test_validate_zip_duplicate_tooth_ids_after_normalization_fails() -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "bases.json",
            json.dumps(
                {
                    "1": {
                        "buccal": {"x": 0.1, "y": 0.2, "z": 0.3},
                        "occlusal": {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 2, "y": 2, "z": 2},
                    },
                    "01": {
                        "buccal": {"x": 0.4, "y": 0.5, "z": 0.6},
                        "occlusal": {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 2, "y": 2, "z": 2},
                    },
                }
            ),
        )
        archive.writestr("Crown_01.xyz", _xyz())
    with pytest.raises(ZipValidationError):
        validate_input_zip(data.getvalue(), max_upload_bytes=1024 * 1024)


def test_validate_zip_bool_coordinates_fail() -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "bases.json",
            json.dumps(
                {
                    "1": {
                        "buccal": {"x": True, "y": 0.2, "z": 0.3},
                        "occlusal": {"x": 1, "y": 1, "z": 1},
                        "origin": {"x": 2, "y": 2, "z": 2},
                    }
                }
            ),
        )
        archive.writestr("Crown_01.xyz", _xyz())
    with pytest.raises(ZipValidationError):
        validate_input_zip(data.getvalue(), max_upload_bytes=1024 * 1024)


def test_parse_xyz_non_finite_value_fails() -> None:
    xyz_text = "\n".join(["0.1 0.2 0.3"] * 1023 + ["NaN 1.0 2.0"])
    with pytest.raises(ZipValidationError):
        parse_xyz_text_strict(xyz_text, "01")


def test_parse_xyz_empty_line_fails() -> None:
    xyz_text = "\n".join(["0.1 0.2 0.3"] * 512 + [""] + ["0.1 0.2 0.3"] * 511)
    with pytest.raises(ZipValidationError):
        parse_xyz_text_strict(xyz_text, "01")
