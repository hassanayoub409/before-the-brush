"""Product settings for the preview studio: samples, detail presets and the style-strength scale."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

# Max side of uploads before any processing, so huge phone photos don't eat memory
MAX_UPLOAD_SIDE = 2000


@dataclass(frozen=True)
class Sample:
    label: str
    file: str
    credit: str


PHOTOS = [
    Sample("Pet portrait", "photos/cat.jpg", "Chelsea the cat. Stefan van der Walt, CC0 (scikit-image sample data)"),
    Sample("Person portrait", "photos/portrait.jpg", "Astronaut Eileen Collins. NASA, public domain (scikit-image sample data)"),
    Sample("Still life", "photos/coffee.jpg", "Coffee cup. Rachel Michetti, CC0 (scikit-image sample data)"),
    Sample("Event photo", "photos/rocket.jpg", "DSCOVR launch. SpaceX, public domain (scikit-image sample data)"),
]

STYLES = [
    Sample("Swirling oil", "styles/van-gogh-starry-night.jpg", "Vincent van Gogh, The Starry Night (1889). Public domain"),
    Sample("Woodblock print", "styles/hokusai-great-wave.jpg", "Katsushika Hokusai, The Great Wave off Kanagawa (c. 1831). Public domain"),
    Sample("Impressionist", "styles/monet-impression-sunrise.jpg", "Claude Monet, Impression, Sunrise (1872). Public domain"),
    Sample("Abstract", "styles/kandinsky-composition-vii.jpg", "Wassily Kandinsky, Composition VII (1913). Public domain"),
    Sample("Gold leaf", "styles/klimt-the-kiss.jpg", "Gustav Klimt, The Kiss (1908). Public domain"),
]


@dataclass(frozen=True)
class Detail:
    label: str
    long_side: int
    steps: int
    hint: str


# Time hints measured on an Intel Mac CPU (~0.6 s per step at 256 px); cost grows with pixel count
DETAILS = [
    Detail("Quick", 256, 120, "256 px · about 1–2 min"),
    Detail("Standard", 320, 200, "320 px · about 3–4 min"),
    Detail("Fine", 400, 300, "400 px · about 7–10 min"),
]

STRENGTHS = ["Light touch", "Gentle", "Balanced", "Strong", "Bold"]


def beta_for(strength_index, alpha=10):
    """Style weight for a strength level. Each level is 10x more style than the previous:
    beta/alpha runs from 1e-9 (Light touch) to 1e-5 (Bold), with 1e-7 as Balanced."""
    return alpha * 10.0 ** (strength_index - 9)


def open_image(source):
    """Open a path or uploaded file, apply the camera's EXIF rotation and drop alpha."""
    image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    image.thumbnail((MAX_UPLOAD_SIDE, MAX_UPLOAD_SIDE))
    return image


def sample_path(sample):
    return SAMPLES / sample.file
