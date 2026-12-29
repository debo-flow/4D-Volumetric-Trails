"""4D Volumetric Trails: Cross-OS 4D motion reconstruction and interactive studio."""

from volumetric_trails.core.config import PipelineConfig, ServerConfig
from volumetric_trails.pipeline.orchestrator import run_pipeline

__all__ = ["PipelineConfig", "ServerConfig", "run_pipeline", "__version__"]
__version__ = "5.0.0"
