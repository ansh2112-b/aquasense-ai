"""SQLAlchemy ORM models matching docs/project_blueprint.md (updated Phase 3)."""

from datetime import date, datetime, timezone
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Classification(Base):
    """Stores microscopic phytoplankton classification records (Module 1)."""

    __tablename__ = "classifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    gradcam_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    predicted_species: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    ecological_group: Mapped[str | None] = mapped_column(String(120), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    top3_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)


class WaterQualityReading(Base):
    """Stores physical, chemical, and biological water-quality measurements (Module 2)."""

    __tablename__ = "water_quality_readings"
    __table_args__ = (
        UniqueConstraint(
            "station_id",
            "recorded_date",
            "depth_category",
            name="uq_station_date_depth",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    station_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    recorded_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    depth_category: Mapped[str] = mapped_column(String(32), nullable=False, default="Surface")
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")
    import_batch: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    # Core parameters
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph: Mapped[float | None] = mapped_column(Float, nullable=True)
    dissolved_oxygen: Mapped[float | None] = mapped_column(Float, nullable=True)
    nitrate: Mapped[float | None] = mapped_column(Float, nullable=True)  # mg N/L (nitrate_nitrite)
    phosphate: Mapped[float | None] = mapped_column(Float, nullable=True)  # ug P/L (soluble_reactive_p)
    chlorophyll_a: Mapped[float | None] = mapped_column(Float, nullable=True)  # ug/L (extracted_chla)
    np_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)  # molar DIN:SRP

    # Additional verified NOAA Enriched (Set C) parameters
    total_p: Mapped[float | None] = mapped_column(Float, nullable=True)  # ug P/L
    ammonia: Mapped[float | None] = mapped_column(Float, nullable=True)  # ug N/L
    specific_conductivity: Mapped[float | None] = mapped_column(Float, nullable=True)  # uS/cm
    turbidity: Mapped[float | None] = mapped_column(Float, nullable=True)  # NTU
    secchi_depth: Mapped[float | None] = mapped_column(Float, nullable=True)  # m

    predictions: Mapped[list["HABPrediction"]] = relationship(
        back_populates="reading",
        cascade="all, delete-orphan",
    )


class HABPrediction(Base):
    """Stores HAB risk assessments and time-series forecasts linked to a reading."""

    __tablename__ = "hab_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    reading_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("water_quality_readings.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)  # risk_assessment | forecast
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)  # Low | Moderate | High
    risk_probabilities_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    predicted_chlorophyll_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    horizon_note: Mapped[str | None] = mapped_column(String(120), nullable=True)
    top_factors_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_version: Mapped[str] = mapped_column(String(120), nullable=False)

    reading: Mapped[WaterQualityReading] = relationship(back_populates="predictions")
