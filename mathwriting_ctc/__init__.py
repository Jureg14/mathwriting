"""MathWriting CTC pipeline. Importing this package has no side effects."""

from .config import Config, ConfigError
from .paths import RunPaths, resolve

__version__ = "2.0.0a1"
__all__ = ["Config", "ConfigError", "RunPaths", "resolve", "__version__"]