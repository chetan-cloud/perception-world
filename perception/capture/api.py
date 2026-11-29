"""Small notebook API; no model downloads or GPU allocation on import."""
from dataclasses import dataclass
import json
from pathlib import Path

from perception.capture.prepare import prepare
from perception.capture.segment import segment

PRESETS = {
    "small": {"sample_fps": 1.0, "max_frames": 16, "max_side": 768},
    "medium": {"sample_fps": 2.0, "max_frames": 48, "max_side": 1024},
}


@dataclass(frozen=True)
class Scene:
    path: Path

    @classmethod
    def prepare(cls, source, output, *, preset="small", **overrides):
        if preset not in PRESETS:
            raise ValueError("Choose preset='small' or 'medium'")
        settings = {**PRESETS[preset], **overrides}
        prepare(source, output, **settings)
        return cls.open(output)

    @classmethod
    def open(cls, path):
        scene = cls(Path(path).resolve())
        manifest = scene.manifest
        if manifest.get("schema_version") != 1 or not manifest.get("frames"):
            raise ValueError("Not a supported prepared scene")
        return scene

    @property
    def manifest(self):
        return json.loads((self.path / "scene.json").read_text())

    @property
    def preview_path(self):
        return self.path / "contact-sheet.jpg"

    def segment(self, output, *, label="selected object", points=None, checkpoint=None, backend="sam2"):
        return segment(self.path, output, label, backend=backend, points=points, checkpoint=checkpoint)

    def reconstruct(self, output, **settings):
        from perception.reconstruction import reconstruct
        return reconstruct(self.path, output, **settings)
