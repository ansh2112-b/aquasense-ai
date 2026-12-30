"""Pydantic v2 request and response schemas (updated Phase 3)."""

from datetime import date, datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class DatabaseStatus(BaseModel):
    """Live SQLite database health summary."""

    connected: bool
    dialect: str
    tables: list[str]
    error: str | None = None


class ModelArtifactStatus(BaseModel):
    """Tracks whether trained model artifacts are present on disk."""

    module: str
    name: str
    artifact_file: str
    loaded: bool
    status: Literal["not_trained", "ready"]
    planned_phase: str


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    timestamp: datetime
    phase: str
    database: DatabaseStatus
    models: list[ModelArtifactStatus]


class StatsResponse(BaseModel):
    """Real record counts from SQLite (zero mock values)."""

    total_classifications: int
    total_water_readings: int
    total_hab_predictions: int
    high_risk_alerts: int
    models_ready: int
    models_total: int


class HABPredictRequest(BaseModel):
    """Input schema for POST /api/hab/predict using canonical NOAA units.

    Note: extracted_chla, extracted_phycocyanin, particulate_microcystin, and
    dissolved_microcystin are strictly NOT accepted (anti-leakage).
    """

    model_config = ConfigDict(extra="forbid")

    station_id: str | None = Field(default=None, max_length=64)
    recorded_date: date | None = None
    model_mode: Literal["auto", "best", "core"] = "auto"

    # Core (Set A) inputs
    ctd_temp: float | None = Field(default=None, ge=-2.0, le=45.0, description="°C")
    ctd_dissolved_oxygen: float | None = Field(default=None, ge=0.0, le=25.0, description="mg/L")
    nitrate_nitrite: float | None = Field(default=None, ge=0.0, le=50.0, description="mg N/L")
    soluble_reactive_p: float | None = Field(default=None, ge=0.0, le=2000.0, description="µg P/L")

    # Enriched (Set C) inputs
    total_p: float | None = Field(default=None, ge=0.0, le=10000.0, description="µg P/L")
    ammonia: float | None = Field(default=None, ge=0.0, le=10000.0, description="µg N/L")
    ctd_specific_conductivity: float | None = Field(default=None, ge=0.0, le=5000.0, description="µS/cm")
    turbidity: float | None = Field(default=None, ge=0.0, le=5000.0, description="NTU")
    secchi_depth: float | None = Field(default=None, ge=0.0, le=30.0, description="m")


class HABPredictResponse(BaseModel):
    """Response schema for POST /api/hab/predict."""

    prediction_id: int | None
    risk_level: Literal["Low", "Moderate", "High"]
    probabilities: dict[str, float]
    confidence: float
    model_name: str
    feature_set: str
    artifact_file: str
    used_fallback: bool
    fallback_reason: str | None = None
    computed_molar_din_srp_ratio: float | None = None
    disclaimer: str
    limitations: list[str]
    saved_to_history: bool


class HABForecastRequest(BaseModel):
    """Input schema for POST /api/hab/forecast (rolling one-step-ahead per station)."""

    station_id: str = Field(..., min_length=1, max_length=64)
    origin_date: date | None = Field(
        default=None,
        description="Use historical station observations strictly <= origin_date. Defaults to latest eligible date.",
    )
    horizon_days: int = Field(default=7, ge=1, le=35, description="Forecast horizon in days (max 35).")


class ActualObservationOut(BaseModel):
    """Optional post-hoc observed next visit (never used as model input)."""

    recorded_date: date
    chlorophyll_a_ug_L: float
    risk_level: Literal["Low", "Moderate", "High"]
    actual_gap_days: int
    error_ug_L: float


class HABForecastHistoryPoint(BaseModel):
    """Historical point strictly <= origin_date used for context & chart rendering."""

    recorded_date: date
    chlorophyll_a_ug_L: float | None
    role: Literal["lag2", "lag1", "origin"]


class HABForecastResponse(BaseModel):
    """Response schema for POST /api/hab/forecast."""

    prediction_id: int | None
    station_id: str
    origin_date: date
    estimated_target_date: date
    horizon_days: int
    predicted_chlorophyll_a_ug_L: float
    derived_risk_level: Literal["Low", "Moderate", "High"]
    persistence_baseline_ug_L: float
    model_name: str
    best_overall_including_persistence: str | None = None
    artifact_file: str
    history_points_used: list[HABForecastHistoryPoint]
    actual_next_observation: ActualObservationOut | None = None
    note: str
    limitations: list[str]
    saved_to_history: bool


class CSVUploadErrorSample(BaseModel):
    row_number: int
    reason: str


class CSVUploadResponse(BaseModel):
    """Summary returned by POST /api/hab/upload-csv."""

    filename: str
    batch_id: str
    saved_upload_path: str
    total_rows: int
    imported_rows: int
    duplicate_rows: int
    rejected_rows: int
    warnings: list[str]
    errors_sample: list[CSVUploadErrorSample]


class StationSummaryOut(BaseModel):
    station_id: str
    reading_count: int
    chla_valid_count: int
    min_date: date | None
    max_date: date | None
    forecast_eligible_origins: int


class TrendPointOut(BaseModel):
    recorded_date: date
    station_id: str
    depth_category: str
    source: str
    temperature_c: float | None
    dissolved_oxygen: float | None
    nitrate: float | None
    phosphate: float | None
    total_p: float | None
    ammonia: float | None
    specific_conductivity: float | None
    turbidity: float | None
    secchi_depth: float | None
    chlorophyll_a: float | None
    np_ratio: float | None
    proxy_risk: Literal["Low", "Moderate", "High"] | None


class TrendsResponse(BaseModel):
    station_id: str | None
    depth_category: str
    total_points: int
    points: list[TrendPointOut]
    summary: dict[str, Any]


class HABHistoryItemOut(BaseModel):
    id: int
    created_at: datetime
    mode: str
    risk_level: str
    probabilities: dict[str, float]
    predicted_chlorophyll_a: float | None
    horizon_note: str | None
    model_version: str
    station_id: str | None
    recorded_date: date | None
    temperature_c: float | None
    dissolved_oxygen: float | None
    nitrate: float | None
    phosphate: float | None
    chlorophyll_a: float | None


class HABHistoryResponse(BaseModel):
    total: int
    items: list[HABHistoryItemOut]


class ClassificationTopKItem(BaseModel):
    """Single top-K probability entry from the phytoplankton classifier."""

    index: int
    label: str
    probability: float
    taxonomic_level: str
    group: str
    hab_note: str
    is_low_support: bool


class OODRejectionInfo(BaseModel):
    """Exact entropy-based unknown-taxa rejection metadata."""

    method: str
    score: float
    threshold: float
    direction: Literal["higher_is_known", "lower_is_known"]
    is_uncertain: bool
    status_label: str
    limitation: str


class ClassifyResponse(BaseModel):
    """Response schema for POST /api/classify."""

    classification_id: int | None
    filename: str
    image_url: str
    gradcam_url: str | None
    display_label: str
    predicted_label: str
    predicted_index: int
    confidence: float
    taxonomic_level: str
    ecological_group: str
    hab_note: str
    is_low_support: bool
    is_uncertain: bool
    top3: list[ClassificationTopKItem]
    ood: OODRejectionInfo
    preprocessing: dict[str, Any]
    gradcam_layer: str | None
    gradcam_dimensions: list[int] | None
    model_name: str
    model_artifact: str
    dataset_scope_note: str
    saved_to_history: bool


class ClassifierClassInfo(BaseModel):
    """Metadata for one of the 20 supported phytoplankton taxa."""

    index: int
    label: str
    slug: str
    taxonomic_level: str
    is_low_support: bool
    group: str
    hab_note: str


class ClassifierClassesResponse(BaseModel):
    """Response schema for GET /api/classify/classes."""

    dataset: str
    revision_sha: str
    doi: str
    licence: str
    taxonomy_scope: str
    num_classes: int
    low_support_classes_lt_100: list[str]
    excluded_known_gap_note: str
    ood_method: str
    ood_threshold: float
    ood_limitation: str
    classes: list[ClassifierClassInfo]


class ClassificationHistoryItemOut(BaseModel):
    """Serialized view of a stored Classification record with preview URLs."""

    id: int
    created_at: datetime
    filename: str
    image_url: str
    gradcam_url: str | None
    predicted_species: str
    display_label: str
    ecological_group: str | None
    confidence: float
    is_uncertain: bool
    top3: list[dict[str, Any]]
    model_version: str


class ClassificationHistoryResponse(BaseModel):
    """Paginated/limited history payload for GET /api/classify/history."""

    total: int
    items: list[ClassificationHistoryItemOut]


class ClassificationRecordOut(BaseModel):
    """Serialized view of a stored Classification record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    filename: str
    image_path: str
    gradcam_path: str | None
    predicted_species: str
    ecological_group: str | None
    confidence: float
    is_uncertain: bool
    top3_json: str
    model_version: str


class WaterQualityReadingOut(BaseModel):
    """Serialized view of a stored WaterQualityReading record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    station_id: str | None
    recorded_date: date | None
    depth_category: str
    source: str
    created_at: datetime
    temperature_c: float | None
    ph: float | None
    dissolved_oxygen: float | None
    nitrate: float | None
    phosphate: float | None
    total_p: float | None
    ammonia: float | None
    specific_conductivity: float | None
    turbidity: float | None
    secchi_depth: float | None
    chlorophyll_a: float | None
    np_ratio: float | None


class HABPredictionOut(BaseModel):
    """Serialized view of a stored HABPrediction record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    reading_id: int
    created_at: datetime
    mode: str
    risk_level: str
    risk_probabilities_json: str
    predicted_chlorophyll_a: float | None
    horizon_note: str | None
    top_factors_json: str
    model_version: str
