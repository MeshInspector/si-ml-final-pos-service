import io
import json
import math
import zipfile
from typing import Any

from shared.errors import ZipValidationError
from shared.models import ParsedToothInput, ParsedZipInput, ToothBase, XYZVector
from shared.utils import MAX_TEETH, normalize_tooth_id

EXPECTED_POINT_COUNT = 1024


def _validate_xyz_vector(obj: Any, field_name: str, tooth_id: str) -> XYZVector:
    if not isinstance(obj, dict):
        raise ZipValidationError(f"Tooth {tooth_id}: field '{field_name}' must be object with x/y/z")
    for axis in ("x", "y", "z"):
        if axis not in obj:
            raise ZipValidationError(f"Tooth {tooth_id}: field '{field_name}' missing '{axis}'")
        if isinstance(obj[axis], bool) or not isinstance(obj[axis], (int, float)):
            raise ZipValidationError(f"Tooth {tooth_id}: field '{field_name}.{axis}' must be numeric")
        if not math.isfinite(float(obj[axis])):
            raise ZipValidationError(f"Tooth {tooth_id}: field '{field_name}.{axis}' must be finite")
    vector = XYZVector(x=float(obj["x"]), y=float(obj["y"]), z=float(obj["z"]))
    if vector.x == 0.0 and vector.y == 0.0 and vector.z == 0.0:
        raise ZipValidationError(f"Tooth {tooth_id}: field '{field_name}' vector must be non-zero")
    return vector


def parse_xyz_text_strict(text: str, tooth_id: str) -> int:
    points_count = 0
    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            raise ZipValidationError(f"Tooth {tooth_id}: empty line at XYZ line {line_idx} is not allowed")
        parts = line.split()
        if len(parts) != 3:
            raise ZipValidationError(f"Tooth {tooth_id}: invalid XYZ line {line_idx}, expected 3 values")
        try:
            coords = (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError as exc:
            raise ZipValidationError(f"Tooth {tooth_id}: invalid float value in XYZ line {line_idx}") from exc
        if not all(math.isfinite(value) for value in coords):
            raise ZipValidationError(f"Tooth {tooth_id}: XYZ line {line_idx} contains non-finite value")
        points_count += 1
    if points_count != EXPECTED_POINT_COUNT:
        raise ZipValidationError(f"Tooth {tooth_id}: expected {EXPECTED_POINT_COUNT} points, got {points_count}")
    return points_count


def _assert_safe_zip_member_names(names: list[str]) -> None:
    seen: set[str] = set()
    for name in names:
        if name != name.strip() or ".." in name or name.startswith("/"):
            raise ZipValidationError("ZIP contains unsafe path entries")
        if name in seen:
            raise ZipValidationError(f"Duplicate ZIP entry: {name}")
        seen.add(name)


def _assert_single_root_bases_json(names: set[str]) -> None:
    bases_entries = [n for n in names if n == "bases.json" or n.endswith("/bases.json")]
    if len(bases_entries) != 1 or "bases.json" not in names:
        raise ZipValidationError("ZIP must contain exactly one bases.json at archive root")


def validate_zip_payload(file_bytes: bytes, max_zip_size_bytes: int) -> ParsedZipInput:
    if not file_bytes:
        raise ZipValidationError("Uploaded file is empty")
    if len(file_bytes) > max_zip_size_bytes:
        raise ZipValidationError(f"ZIP is too large, max allowed is {max_zip_size_bytes} bytes", status_code=413, code="payload_too_large")
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as archive:
            raw_names = archive.namelist()
            _assert_safe_zip_member_names(raw_names)
            all_names = set(raw_names)
            _assert_single_root_bases_json(all_names)

            try:
                bases_data = json.loads(archive.read("bases.json").decode("utf-8"))
            except Exception as exc:
                raise ZipValidationError("Cannot parse bases.json as UTF-8 JSON") from exc

            if not isinstance(bases_data, dict):
                raise ZipValidationError("bases.json root must be an object")

            teeth: dict[str, ParsedToothInput] = {}
            expected_cloud_paths: set[str] = set()
            for raw_tooth_id, tooth_base in bases_data.items():
                try:
                    tooth_id = normalize_tooth_id(str(raw_tooth_id))
                except Exception as exc:
                    raise ZipValidationError(f"Invalid tooth id: {raw_tooth_id}") from exc

                if tooth_id in teeth:
                    raise ZipValidationError(f"Duplicate tooth id after normalization: {tooth_id}")
                if not isinstance(tooth_base, dict):
                    raise ZipValidationError(f"Tooth {tooth_id}: entry must be object")
                for field in ("buccal", "occlusal", "origin"):
                    if field not in tooth_base:
                        raise ZipValidationError(f"Tooth {tooth_id}: missing '{field}'")

                cloud_path = f"Crown_{tooth_id}.xyz"
                expected_cloud_paths.add(cloud_path)
                if cloud_path not in all_names:
                    raise ZipValidationError(f"Tooth {tooth_id}: missing file {cloud_path}")

                try:
                    xyz_text = archive.read(cloud_path).decode("utf-8")
                except Exception as exc:
                    raise ZipValidationError(f"Tooth {tooth_id}: cannot read {cloud_path} as UTF-8") from exc

                teeth[tooth_id] = ParsedToothInput(
                    tooth_id=tooth_id,
                    base=ToothBase(
                        buccal=_validate_xyz_vector(tooth_base["buccal"], "buccal", tooth_id),
                        occlusal=_validate_xyz_vector(tooth_base["occlusal"], "occlusal", tooth_id),
                        origin=_validate_xyz_vector(tooth_base["origin"], "origin", tooth_id),
                    ),
                    point_count=parse_xyz_text_strict(xyz_text, tooth_id),
                    cloud_path=cloud_path,
                )
            if not teeth:
                raise ZipValidationError("bases.json does not contain teeth")
            if len(teeth) > MAX_TEETH:
                raise ZipValidationError(f"Too many teeth declared, max is {MAX_TEETH}")

            actual_cloud_paths = {name for name in all_names if name.startswith("Crown_") and name.endswith(".xyz")}
            extra_clouds = sorted(actual_cloud_paths - expected_cloud_paths)
            if extra_clouds:
                raise ZipValidationError(f"ZIP contains extra cloud files not declared in bases.json: {extra_clouds}")

            allowed = {"bases.json"} | expected_cloud_paths
            unexpected = sorted(all_names - allowed)
            if unexpected:
                raise ZipValidationError(f"ZIP contains disallowed files: {unexpected}")

            return ParsedZipInput(tooth_ids=sorted(teeth.keys()), teeth=teeth)
    except zipfile.BadZipFile as exc:
        raise ZipValidationError("Invalid ZIP archive") from exc
