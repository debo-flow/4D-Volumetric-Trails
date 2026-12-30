"""4D Volumetric Trails: Cross-OS 4D motion reconstruction and interactive studio."""

from volumetric_trails.backends.models import download_model, resolve_cached_models
from volumetric_trails.core.config import PipelineConfig, ServerConfig
from volumetric_trails.pipeline.orchestrator import run_pipeline

__all__ = [
    "PipelineConfig",
    "ServerConfig",
    "download_model",
    "resolve_cached_models",
    "run_pipeline",
    "__version__",
]
__version__ = "5.1.0"
