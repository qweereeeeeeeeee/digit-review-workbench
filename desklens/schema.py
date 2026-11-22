from typing import Optional, Literal
from pydantic import BaseModel, AwareDatetime, Field, ConfigDict, model_validator

class Instance(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    label: str = Field(min_length=1, max_length=200)
    confidence: float = Field(default=1, ge=0, le=1)
    bbox: Optional[tuple[float, float, float, float]] = None
    shape: list[float] = Field(default_factory=list, max_length=128)
    mask_path: Optional[str] = None

    @model_validator(mode='after')
    def validate_geometry(self):
        import math
        if self.bbox:
            x1, y1, x2, y2 = self.bbox
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError('bbox must be nonempty normalized xyxy')
        if any(not math.isfinite(x) for x in self.shape):
            raise ValueError('shape must be finite')
        return self

class Frame(BaseModel):
    model_config = ConfigDict(extra='forbid')
    station: str = Field(min_length=1)
    timestamp: str
    instances: list[Instance] = Field(max_length=100)

    @model_validator(mode='after')
    def unique_ids(self):
        if len({x.id for x in self.instances}) != len(self.instances):
            raise ValueError('instance ids must be unique')
        return self


class OutputInstance(BaseModel):
    instance_id: str
    label_raw: str
    label_canonical: str
    bbox_xyxy_norm: Optional[tuple[float, float, float, float]]
    mask_ref: Optional[str]
    source_confidence: Optional[float] = Field(ge=0, le=1)
    provenance: dict


class BranchOutput(BaseModel):
    status: Literal['succeeded', 'failed', 'skipped']
    instances: list[OutputInstance] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    error_code: Optional[str] = None


class RunOutput(BaseModel):
    schema_version: Literal['3.0'] = '3.0'
    run_id: str
    station_id: str
    captured_at: AwareDatetime
    input_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    branches: dict[str, BranchOutput]
    verification: Optional[dict] = None
    warnings: list[str] = Field(default_factory=list)
    artifacts: dict = Field(default_factory=dict)
