"""Pydantic models shared by ingress validation and ML client input."""

from pydantic import BaseModel, Field


class XYZVector(BaseModel):
    x: float
    y: float
    z: float


class ToothBase(BaseModel):
    buccal: XYZVector
    occlusal: XYZVector
    origin: XYZVector


class ParsedToothInput(BaseModel):
    tooth_id: str = Field(pattern=r"^\d{2}$")
    base: ToothBase
    point_count: int
    cloud_path: str


class ParsedZipInput(BaseModel):
    tooth_ids: list[str]
    teeth: dict[str, ParsedToothInput]
