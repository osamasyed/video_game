"""Look for things that would seem wrong in the finished neighborhood.

Usage: python pipeline/check.py [data_dir] [street name]

Reads world.json and terrain.json, and prints a count and a few map positions
(metres east and north of the centre) for each kind of fault.
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "unreal" / "data"
    world, terrain = (json.loads((source / f"{n}.json").read_text()) for n in ("world", "terrain"))
    street = [LineString(s["line"]) for s in world["streets"] if len(sys.argv) > 2 and sys.argv[2] in s["name"]]
    area = unary_union(street).buffer(45) if street else box(*[-world["half"] + 3] * 2, *[world["half"] - 3] * 2)
    layer = {k: unary_union([shapely.make_valid(Polygon(p[0], p[1:])) for p in v]) for k, v in world["map"].items()}
    walls = [Polygon(w) for w in world["walls"]]
    fences = [LineString(f) for f in world["fences"]]
    trees = [Point(t[:2]) for t in world["trees"]]
    water = unary_union([Polygon(w["outer"], w["holes"]) for w in world["water"]])
    decks = [(LineString([p[:2] for p in d["line"]]).buffer(d["half"]), d["kind"]) for d in world["decks"]]
    solid = unary_union(walls)
    shapely.prepare(solid)
    for shape in layer.values():
        shapely.prepare(shape)
    lines = unary_union(fences)
    z = np.array(terrain["cm"]).reshape(terrain["n"], -1) / 100
    faults = {}

    def note(name, spots):
        faults[name] = [(round(p.x), round(p.y)) for p in spots if area.contains(p)]

    # A closed fence line ends at a house or meets another fence.
    ends = []
    fence_index = shapely.STRtree(fences)

    def neighbours(i, reach):
        return unary_union([fences[j] for j in fence_index.query(fences[i], "dwithin", reach) if j != i])

    for i, f in enumerate(fences):
        others = neighbours(i, 0.5)
        for p in (Point(f.coords[0]), Point(f.coords[-1])):
            if f.is_ring or p.distance(solid) < 0.35 or (not others.is_empty and p.distance(others) < 0.15):
                continue
            ends.append(p)
    note("fence ends in the open", ends)
    doubles = []
    for i, f in enumerate(fences):
        # A strip between two fences, too narrow to be a path.
        near = neighbours(i, 6).buffer(5, cap_style="flat").difference(neighbours(i, 0.5).buffer(0.2)).intersection(f)
        near = near.difference(unary_union([f.boundary.buffer(5.5), solid.buffer(3)]))
        if near.length > 4:
            doubles.append(near.centroid)
    note("two fences side by side", doubles)
    note("fence through a house", [f.centroid for f in fences if f.intersection(solid.buffer(-0.2)).length > 0.3])
    for key in ("road", "walk", "drive"):
        hit = lines.intersection(layer[key])
        note(f"fence across a {key}", [g.centroid for g in getattr(hit, "geoms", [hit]) if g.length > 0.3])
        note(f"tree on a {key}", [t for t in trees if layer[key].distance(t) < 0.3])
        inside = layer[key].intersection(solid.buffer(-0.3))
        note(f"{key} under a building", [g.centroid for g in getattr(inside, "geoms", [inside]) if g.area > 1])
    note("tree against a building", [t for t in trees if t.distance(solid) < 1.2])
    note("tree in water", [t for t in trees if water.contains(t)])
    note("tree on a fence", [t for t in trees if t.distance(lines) < 0.35])
    index = shapely.STRtree(walls)
    note("buildings overlap", [w.intersection(walls[j]).centroid for i, w in enumerate(walls) for j in index.query(w, "intersects") if j > i and w.intersection(walls[j]).area > 0.5])
    note("building in water", [w.centroid for w in walls if w.intersection(water).area > 1])
    bridges = unary_union([d for d, _ in decks])
    wet = unary_union([layer["road"], layer["walk"]]).intersection(water).difference(bridges.buffer(0.5))
    note("road or path under water", [g.centroid for g in getattr(wet, "geoms", [wet]) if g.area > 2])

    def height(p):
        i, j = (np.clip((np.array([p.x, p.y]) + terrain["half"]) / terrain["step"], 0, terrain["n"] - 1)).round().astype(int)
        return z[j, i]

    floating = []
    for h, w in zip(world["houses"], walls):
        drop = [h["ground"] - height(Point(c)) for c in w.exterior.coords]
        if max(drop) > 0.75 or min(drop) < -0.9:
            floating.append(w.centroid)
    note("house floats or sinks", floating)
    note("house with no driveway", [w.centroid for w in walls[:len(world["houses"])] if w.distance(layer["drive"]) > 1])
    bumps = np.argwhere(np.abs(np.diff(z, axis=0))[:, :-1] + np.abs(np.diff(z, axis=1))[:-1] > 2.4)
    note("sudden step in the ground", [Point(i * 2 - terrain["half"], j * 2 - terrain["half"]) for j, i in bumps])
    odd = [h for h in world["houses"] if not 2.4 <= h["eaves"][0] <= 4 or not h["low"] + h["high"]]
    note("house with odd height", [walls[world["houses"].index(h)].centroid for h in odd])

    for name, spots in faults.items():
        print(f"{len(spots):5d}  {name}  {spots[:5] if spots else ''}")
    return sum(map(len, faults.values()))


if __name__ == "__main__":
    print(f"{main():5d}  in total")
