"""Draw the in-game GPS map from the neighborhood data.

Usage: python unreal/make_map.py [data_dir] [output_dir]

Writes gps_map.png (north up, covering the whole mapped square) and gps.json
with its size in metres and the street centre lines. Needs pillow.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE, SMOOTH = 2048, 2
COLORS = {
    "land": (38, 46, 43), "play": (74, 66, 50), "pitch": (52, 72, 78), "water": (43, 92, 122), "walk": (92, 98, 96),
    "drive": (66, 71, 72), "house": (84, 78, 72), "road": (190, 196, 200), "bridge": (190, 196, 200),
}


def main():
    here = Path(__file__).resolve().parent
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "gps"
    out.mkdir(parents=True, exist_ok=True)
    world = json.loads((source / "world.json").read_text())
    half, big = world["half"], SIZE * SMOOTH
    image = Image.new("RGB", (big, big), COLORS["land"])
    draw = ImageDraw.Draw(image)

    def pixels(points):
        return [((p[0] + half) / (2 * half) * big, (half - p[1]) / (2 * half) * big) for p in points]

    def shapes(polygons, color):
        """Fill each outline but not its holes, such as the lawn inside a loop of road."""
        mask = Image.new("L", (big, big), 0)
        pen = ImageDraw.Draw(mask)
        for outline, *holes in polygons:
            pen.polygon(pixels(outline), fill=255)
            for hole in holes:
                pen.polygon(pixels(hole), fill=0)
        image.paste(color, mask=mask)

    layers = world["map"]
    for key in ("play", "pitch"):
        shapes(layers[key], COLORS[key])
    shapes([[w["outer"], *w["holes"]] for w in world["water"]], COLORS["water"])
    shapes(layers["walk"], COLORS["walk"])
    shapes(layers["drive"], COLORS["drive"])
    for wall in world["walls"]:
        draw.polygon(pixels(wall), fill=COLORS["house"])
    shapes(layers["road"], COLORS["road"])
    for deck in world["decks"]:
        width = max(int(2 * deck["half"] / (2 * half) * big), 1)
        draw.line(pixels(deck["line"]), fill=COLORS["bridge" if deck["kind"] == "road" else "walk"], width=width)
    image.resize((SIZE, SIZE), Image.LANCZOS).save(out / "gps_map.png")
    info = {"half_m": half, "size_px": SIZE, "streets": world["streets"], "credit": world["credit"]}
    (out / "gps.json").write_text(json.dumps(info, separators=(",", ":")))


if __name__ == "__main__":
    main()
