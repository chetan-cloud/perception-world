"""Prepare captures and run optional segmentation backends."""
from perception.capture.api import Scene, PRESETS
from perception.capture.prepare import prepare
from perception.capture.segment import segment

__all__ = ["Scene", "PRESETS", "prepare", "segment"]
