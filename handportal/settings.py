import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

FILLS = [
    "Color bands",
    "Thermal",
    "Neon edges",
    "Kaleidoscope",
    "Halftone",
    "Glass",
    "Rewind",
    "Slit scan",
    "Space",
]
SHAPES = ["Frame", "Web"]
DISK_COLORS = ["Ember", "Ice", "Violet", "Acid"]
RESOLUTIONS = ["640x480", "1280x720", "1920x1080"]


@dataclass
class Settings:
    camera: str = ""
    resolution: str = "1280x720"
    mirror: bool = True
    room_light: float = 1.0

    virtual_camera: bool = False
    virtual_unmirror: bool = True

    show_tracking: bool = True
    show_labels: bool = True
    smoothing: float = 0.5
    sync_video: bool = True

    portal: bool = True
    fill: int = 0
    shape: int = 0
    detail: float = 0.4
    intensity: float = 1.0
    speed: float = 0.5
    edge_glow: float = 0.5

    hole: bool = False
    hole_follow: bool = True
    hole_size: float = 1.0
    hole_spin: float = 1.0
    hole_tilt: float = 14.0
    hole_brightness: float = 1.0
    hole_color: int = 0
    hole_warp: float = 0.08

    lightning: bool = False
    sparks: bool = False
    circles: bool = False
    painting: bool = False
    bloom: float = 0.5
    gestures: bool = False

    def frame_size(self):
        w, h = self.resolution.split("x")
        return int(w), int(h)


def config_path():
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "HandPortal" / "settings.json"


def load(path=None):
    path = path or config_path()
    s = Settings()
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return s
    if not isinstance(data, dict):
        return s
    for f in fields(Settings):
        value = data.get(f.name)
        default = getattr(s, f.name)
        if isinstance(default, float) and type(value) is int:
            value = float(value)
        if type(value) is type(default):
            setattr(s, f.name, value)
    # indices can go stale when the lists change between versions
    for name, options in (("fill", FILLS), ("shape", SHAPES), ("hole_color", DISK_COLORS)):
        if not 0 <= getattr(s, name) < len(options):
            setattr(s, name, 0)
    if s.resolution not in RESOLUTIONS:
        s.resolution = Settings.resolution
    return s


def save(s, path=None):
    path = path or config_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(s), indent=2), "utf-8")
    except OSError as e:
        print(f"could not save settings: {e}")
