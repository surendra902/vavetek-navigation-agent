"""Input contracts. Keep JSON shape separate from geometric operations."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Point = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Path3D = tuple[Point, ...]
Limit = Annotated[FiniteFloat, Field(ge=0)]
Preference = Literal["shortest", "clearance"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Box(Model):
    min: Point
    max: Point

    @model_validator(mode="after")
    def ordered(self):
        if any(a > b for a, b in zip(self.min, self.max)):
            raise ValueError("Box minimum exceeds maximum")
        return self


class Obstacle(Box):
    id: str | None = None


class Scene(Model):
    id: str = Field(min_length=1)
    bounds: Box
    start: Point
    goal: Point
    max_altitude: FiniteFloat
    max_distance: Limit
    clearance: Limit
    obstacles: list[Obstacle]
    preference: Preference = "shortest"

    @classmethod
    def read(cls, file: Path):
        return cls.model_validate_json(file.read_bytes())

    @property
    def ceiling(self):
        return min(self.bounds.max[2], self.max_altitude)


class Changes(Model):
    preference: Preference | None = None
    max_altitude: FiniteFloat | None = None
    max_distance: Limit | None = None
    clearance: Limit | None = None
    obstacle_case: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    obstacles: list[Obstacle] | None = None
    start: Point | None = None
    goal: Point | None = None
