"""High-throughput non-agentic Healthcare Entity Resolution engine (FEBRL)."""

from enterprise_er.config import ERConfig, load_config
from enterprise_er.service import EntityResolutionService

__all__ = ["ERConfig", "EntityResolutionService", "load_config"]
