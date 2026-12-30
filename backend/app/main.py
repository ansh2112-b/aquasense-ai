"""FastAPI application entrypoint for AquaSense AI."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.routers import classify, hab, health, history, reports


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema cleanly on startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend API for AI-Based Phytoplankton Classification (Module 1 — MobileNetV2 + Grad-CAM) "
        "and Harmful Algal Bloom (HAB) Forecasting (Module 2 — NOAA Lake Erie ML)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(history.router)
app.include_router(classify.router)
app.include_router(hab.router)
app.include_router(reports.router)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Basic root endpoint redirecting users to health and OpenAPI docs."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "health": "/api/health",
        "docs": "/docs",
    }
