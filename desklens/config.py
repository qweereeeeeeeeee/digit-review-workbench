"""YAML defaults, DESKLENS__SECTION__KEY overrides and validated values."""
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ConfigDict, FiniteFloat, model_validator
import yaml

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')

class Alignment(Strict):
    semantic_weight: float = Field(default=.6, ge=0)
    spatial_weight: float = Field(default=.4, ge=0)
    threshold: float = Field(default=.55, gt=0, le=1)
    min_box_iou: float = Field(default=.05, ge=0, le=1)
    min_semantic: float = Field(default=.25, ge=0, le=1)
    ambiguity_margin: float = Field(default=.12, ge=0, le=1)

class Temporal(Strict):
    semantic_weight: float = Field(default=.45, ge=0)
    shape_weight: float = Field(default=.25, ge=0)
    spatial_weight: float = Field(default=.3, ge=0)
    threshold: float = Field(default=.6, gt=0, le=1)
    movement_threshold: float = Field(default=.1, ge=0, le=1)
    distance_scale: float = Field(default=.4, gt=0)

class Verification(Strict):
    evidence_threshold: float = Field(default=.5, ge=0, le=1)
    clipped_fraction: float = Field(default=.90, gt=0, le=1)
    local_iou: float = Field(default=.35, gt=0, le=1)
    max_local_reviews: int = Field(default=3, ge=0, le=20)

class Runtime(Strict):
    timeout_seconds: float = Field(default=120, gt=0)
    api_extra_body: dict = Field(default_factory=dict)
    max_tokens: int = Field(default=3000,ge=128,le=32000)
    api_retries: int = Field(default=3, ge=1, le=8)
    circuit_failures: int = Field(default=3, ge=1)
    cooldown_seconds: float = Field(default=60, gt=0)
    cpu_resolution: int = Field(default=640, ge=32, le=2048)
    gpu_resolution: int = Field(default=1024, ge=32, le=2048)
    gpu_memory_gb: float = Field(default=6, gt=0)
    yolo_model: str = 'models/yolo11n.pt'
    sam_model: str = 'models/mobile_sam.pt'
    vocabulary_model: str = 'models/yoloe-11s-seg-pf.pt'
    vocabulary_resolution: int = Field(default=832, ge=32, le=1536)
    vocabulary_confidence: float = Field(default=.09, gt=0, le=1)
    gpu_yolo_model: str = 'models/yolo11s.pt'
    detection_confidence: float = Field(default=.25,ge=0,le=1)
    max_instances: int = Field(default=100,ge=1,le=100)


class Multiview(Strict):
    enabled: bool = False
    crop_visible_matching: bool = True
    tile_fraction: float = Field(default=.65, gt=.5, lt=1)
    max_views: int = Field(default=5, ge=1, le=5)
    duplicate_iou: float = Field(default=.55, gt=0, le=1)
    fragment_ios: float = Field(default=.9, gt=0, le=1)
    conflict_iou: float = Field(default=.65, gt=0, le=1)
    budget_seconds: float = Field(default=180, gt=0)


class RegionVerification(Strict):
    context_padding: float = Field(default=.18, ge=0, le=.5)
    semantic_threshold: float = Field(default=.8, gt=0, le=1)
    spatial_threshold: float = Field(default=.25, gt=0, le=1)
    match_threshold: float = Field(default=.5, gt=0, le=1)
    target_threshold: float = Field(default=.35, gt=0, le=1)
    ambiguity_margin: float = Field(default=.08, ge=0, le=1)
    min_mask_fraction: float = Field(default=.015, gt=0, le=1)
    max_mask_fraction: float = Field(default=.95, gt=0, le=1)
    budget_seconds: float = Field(default=150, gt=0, le=600)

class LabelRelation(Strict):
    left: str
    right: str
    min_iou: float = Field(default=.75, gt=0, le=1)
    score: float = Field(default=.85, gt=0, le=1)

class PlaneCalibration(Strict):
    version: str = Field(min_length=1)
    unit: str = Field(default='relative_plane', min_length=1)
    image_points: list[tuple[FiniteFloat, FiniteFloat]] = Field(min_length=4, max_length=64)
    plane_points: list[tuple[FiniteFloat, FiniteFloat]] = Field(min_length=4, max_length=64)
    bounds: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    max_reprojection_error: float = Field(gt=0)
    max_reference_drift: float = Field(default=.025, gt=0, le=1)

    @model_validator(mode='after')
    def validate_points(self):
        if len(self.image_points) != len(self.plane_points):
            raise ValueError('Image and plane point counts must match')
        if any(not 0 <= value <= 1 for point in self.image_points for value in point):
            raise ValueError('Calibration image points must be normalized')
        left, top, right, bottom = self.bounds
        if left >= right or top >= bottom:
            raise ValueError('Invalid plane bounds')
        return self


class Settings(Strict):
    # Independent inventory experiment, thresholds applied to visible SAM pixels.
    duplicate_mask_iou: float = Field(default=.8, gt=0, le=1)
    max_exclusive_fraction: float = Field(default=.15, ge=0, lt=1)
    min_owned_fraction: float = Field(default=.25, gt=0, le=1)
    vocabulary: dict[str,list[str]] = Field(default_factory=dict)
    vocabulary_duplicate_iou: float = Field(default=.45,gt=0,le=1)
    laptop_part_containment: float = Field(default=.85,gt=0,le=1)
    brush_min_dots: int = Field(default=18,ge=10,le=100)
    inventory_focus: str = ''
    bottle_distractors: list[str] = Field(default_factory=lambda:['boot','floor fan','speaker','cup','can','jar','vase','box'])
    bottle_proposal_confidence: float = Field(default=.25,gt=0,le=1)
    recount_limit: int = Field(default=1, ge=0, le=4)
    label_relations: list[LabelRelation] = Field(default_factory=list)
    alignment: Alignment = Field(default_factory=Alignment)
    temporal: Temporal = Field(default_factory=Temporal)
    verification: Verification = Field(default_factory=Verification)
    runtime: Runtime = Field(default_factory=Runtime)
    multiview: Multiview = Field(default_factory=Multiview)
    region: RegionVerification = Field(default_factory=RegionVerification)
    calibrations: dict[str, PlaneCalibration] = Field(default_factory=dict)
    recount_aliases: dict[str, list[str]] = Field(default_factory=dict)
    aliases: dict[str, list[str]] = Field(default_factory=dict)

def load_config(path='config/default.yaml'):
    load_dotenv()
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    for key, value in os.environ.items():
        if key.startswith('DESKLENS__'):
            parts = key.lower().split('__')[1:]
            if len(parts) != 2:
                raise ValueError('Environment key must have section and field')
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            data.setdefault(parts[0], {})[parts[1]] = value
    settings = Settings.model_validate(data)
    for weights in (settings.alignment, settings.temporal):
        if sum(v for k, v in weights.model_dump().items() if k.endswith('_weight')) <= 0:
            raise ValueError('At least one matching weight must be positive')
    return settings
