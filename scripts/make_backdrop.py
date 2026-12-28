"""Draws the soft picture behind the glass: library shelves, out of focus.

    pip install pillow && python scripts/make_backdrop.py
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "app" / "static"
W, H = 1600, 1000
STAGES = [(49, 87, 224), (217, 138, 0), (138, 79, 208), (19, 138, 94)]  # the colours of the four stages
LOOKS = {
    "day": {"wall": (226, 228, 229), "shelf": (176, 179, 181), "books": (188, 246), "tint": 0.42},
    "night": {"wall": (16, 19, 25), "shelf": (8, 10, 13), "books": (26, 66), "tint": 0.38},
}


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def draw(look: dict) -> Image.Image:
    rnd = random.Random(7)
    img = Image.new("RGB", (W, H), look["wall"])
    d = ImageDraw.Draw(img)
    rows = 4
    row = H // rows
    for r in range(rows):
        floor = (r + 1) * row - 14
        x = -20
        while x < W:
            if rnd.random() < 0.09:  # a gap on the shelf
                x += rnd.randint(40, 130)
                continue
            wide, tall = rnd.randint(22, 62), rnd.randint(int(row * 0.62), int(row * 0.9))
            grey = rnd.randint(*look["books"])
            colour = (grey, grey, grey + 2)
            if rnd.random() < 0.13:
                colour = mix(colour, rnd.choice(STAGES), look["tint"])
            d.rectangle([x, floor - tall, x + wide, floor], fill=colour)
            band = mix(colour, look["shelf"], 0.4)  # the label on the spine
            d.rectangle([x, floor - tall * 0.8, x + wide, floor - tall * 0.72], fill=band)
            x += wide + rnd.randint(1, 4)
        d.rectangle([0, floor, W, floor + 14], fill=look["shelf"])
    return img.filter(ImageFilter.GaussianBlur(11))


for name, look in LOOKS.items():
    path = OUT / f"shelves-{name}.webp"
    draw(look).save(path, quality=62, method=6)
    print(path.name, path.stat().st_size)
