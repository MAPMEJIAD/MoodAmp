"""Resources resolved relative to the project, independent of the working directory."""
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SHADERS = ASSETS / "shaders"
MODEL = ASSETS / "charlie" / "source" / "Charlie Rose - Rocker Punk Girl v2.glb"
BACKGROUND = ASSETS / "images" / "background.jfif"
AMPLIFIER = ASSETS / "images" / "amplifier.png"
YARD = ASSETS / "images" / "двор.png"
RHYTHM_AMP = ASSETS / "images" / "комбик.png"
