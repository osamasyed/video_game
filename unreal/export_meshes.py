"""Turn the neighborhood data into mesh files that Unreal can import.

Usage: python unreal/export_meshes.py [data_dir] [output_dir]

Reads world.json, ground.json and terrain.json (from pipeline/build.py) and
writes one .glb per part, plus level.json with the start point and tree list.
Needs numpy and shapely.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, box
from shapely.ops import unary_union

EDGE = 25                 # the player stops this far inside the mapped area
LIFT = {"road": -0.08, "pool": -0.12}
WALL_COLORS, ROOF_COLORS = 6, 4


class Land:
    def __init__(self, terrain):
        self.half, self.step, self.n = terrain["half"], terrain["step"], terrain["n"]
        self.z = np.array(terrain["cm"], float).reshape(self.n, self.n) / 100

    def height(self, x, y):
        u = np.clip((np.asarray(x, float) + self.half) / self.step, 0, self.n - 1.001)
        v = np.clip((np.asarray(y, float) + self.half) / self.step, 0, self.n - 1.001)
        i, j = u.astype(int), v.astype(int)
        u, v, z = u - i, v - j, self.z
        return (z[j, i] * (1 - u) + z[j, i + 1] * u) * (1 - v) + (z[j + 1, i] * (1 - u) + z[j + 1, i + 1] * u) * v


class Mesh:
    """Triangles grouped by material, in map metres (x east, y north, z up)."""

    def __init__(self):
        self.parts = {}

    def add(self, material, triangles, normals=None):
        t = np.asarray(triangles, float).reshape(-1, 3, 3)
        if normals is None:
            normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            size = np.linalg.norm(normals, axis=1)
            keep = size > 1e-9
            t, normals = t[keep], normals[keep] / size[keep, None]
            normals = np.repeat(normals[:, None], 3, axis=1)
        self.parts.setdefault(material, []).append((t, np.asarray(normals, float).reshape(-1, 3, 3)))

    def quad(self, material, a, b, c, d):
        """Corners run anticlockwise seen from outside."""
        self.add(material, [[a, b, c], [a, c, d]])

    def count(self):
        return sum(len(t) for part in self.parts.values() for t, _ in part)

    def write(self, path):
        """Write a binary glTF file, which is y-up with x east and z south."""
        blob, views, accessors, primitives, materials = bytearray(), [], [], [], []

        def store(array, target, kind, component, bounds=False):
            while len(blob) % 4:
                blob.append(0)
            data = array.tobytes()
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
            blob.extend(data)
            entry = {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind}
            if bounds:
                entry.update(min=array.min(0).tolist(), max=array.max(0).tolist())
            accessors.append(entry)
            return len(accessors) - 1

        def turn(v):
            return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1).reshape(-1, 3).astype("<f4")

        for name, chunks in self.parts.items():
            t = np.concatenate([c[0] for c in chunks])
            n = np.concatenate([c[1] for c in chunks])
            vertices = np.concatenate([turn(t), turn(n), surface_uv(t).reshape(-1, 2).astype("<f4")], 1)
            vertices, index = np.unique(vertices, axis=0, return_inverse=True)
            primitives.append({
                "attributes": {
                    "POSITION": store(vertices[:, :3].copy(), 34962, "VEC3", 5126, True),
                    "NORMAL": store(vertices[:, 3:6].copy(), 34962, "VEC3", 5126),
                    "TEXCOORD_0": store(vertices[:, 6:].copy(), 34962, "VEC2", 5126),
                },
                "indices": store(index.reshape(-1).astype("<u4"), 34963, "SCALAR", 5125),
                "material": len(materials),
            })
            materials.append({"name": f"M_{name}", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.9}})
        while len(blob) % 4:
            blob.append(0)
        name = path.stem
        doc = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
            "meshes": [{"name": name, "primitives": primitives}], "materials": materials,
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
        }
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        path.write_bytes(
            struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
        print(f"  {path.name}: {self.count()} triangles, {path.stat().st_size / 1024:.0f} KB")


def surface_uv(t):
    """Texture positions in metres: flat for ground and roofs, upright for walls."""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    along = np.stack([-n[:, 1], n[:, 0]], -1)
    size = np.linalg.norm(along, axis=1)
    along = np.where(size[:, None] > 1e-6, along / np.maximum(size, 1e-6)[:, None], [1.0, 0.0])
    wall = np.abs(n[:, 2]) < 0.3
    upright = np.stack([(t[..., :2] * along[:, None]).sum(-1), -t[..., 2]], -1)
    flat = np.stack([t[..., 0], -t[..., 1]], -1)
    return np.where(wall[:, None, None], upright, flat)


def ground_mesh(data):
    m = Mesh()
    for key, part in data.items():
        if not part["tri"]:
            continue
        v = np.column_stack([np.array(part["xy"], float).reshape(-1, 2), np.array(part["z"], float)]) / 100
        v[:, 2] += LIFT.get(key, 0)
        tri = np.array(part["tri"]).reshape(-1, 3)
        t = v[tri]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        flip = n[:, 2] < 0
        tri[flip] = tri[flip][:, ::-1]
        n[flip] *= -1
        smooth = np.zeros_like(v)
        for k in range(3):
            np.add.at(smooth, tri[:, k], n)
        smooth /= np.maximum(np.linalg.norm(smooth, axis=1), 1e-12)[:, None]
        m.add(key.capitalize(), v[tri], smooth[tri])
    return m


def curb_mesh(outlines, land):
    m = Mesh()
    for shape in outlines:
        for ring in shape:
            pts = np.array(LineString(ring).segmentize(4).coords)
            z = land.height(*pts.T)
            low, high = np.column_stack([pts, z - 0.2]), np.column_stack([pts, z + 0.03])
            for i in range(1, len(pts)):
                # Seen from the road, but which side that is varies, so draw both.
                m.quad("Curb", low[i - 1], low[i], high[i], high[i - 1])
                m.quad("Curb", low[i], low[i - 1], high[i - 1], high[i])
    return m


def house_mesh(houses):
    m = Mesh()
    for index, h in enumerate(houses):
        wall, roof = f"Wall{index * 7 % WALL_COLORS}", f"Roof{index * 5 % ROOF_COLORS}"
        c, s = np.cos(h["angle"]), np.sin(h["angle"])

        def at(x, y, z):
            return [x * c - y * s, x * s + y * c, h["ground"] + z]

        def block(rect, bottom, eave):
            x0, y0, x1, y1 = rect
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for i, p in enumerate(corners):
                q = corners[(i + 1) % 4]
                m.quad(wall, at(*p, bottom), at(*q, bottom), at(*q, eave), at(*p, eave))
            if h["flat"]:
                m.quad(roof, *[at(*p, eave) for p in corners])
                return
            # Hipped roof with a small overhang. Overlapping wings form the valleys.
            o = 0.45
            ax, ay, bx, by = x0 - o, y0 - o, x1 + o, y1 + o
            run = min(bx - ax, by - ay) / 2
            low = eave - o * h["pitch"]
            top = low + run * h["pitch"]
            wide = bx - ax > by - ay
            r0 = (ax + run, (ay + by) / 2) if wide else ((ax + bx) / 2, ay + run)
            r1 = (bx - run, (ay + by) / 2) if wide else ((ax + bx) / 2, by - run)
            A, B, C, D = at(ax, ay, low), at(bx, ay, low), at(bx, by, low), at(ax, by, low)
            P, Q = at(*r0, top), at(*r1, top)
            if wide:
                m.quad(roof, A, B, Q, P); m.quad(roof, C, D, P, Q); m.add(roof, [[B, C, Q], [D, A, P]])
            else:
                m.quad(roof, B, C, Q, P); m.quad(roof, D, A, P, Q); m.add(roof, [[A, B, P], [C, D, Q]])
            m.quad(wall, D, C, B, A)

        for r in h["low"]:
            block(r, -0.8, h["eaves"][0])
        for r in h["high"]:
            block(r, -0.8, h["eaves"][1])
    return m


def strip(m, material, line, land, bottom, top, thick):
    """An upright board following the ground along a line."""
    pts = np.array(line.segmentize(3).coords)
    d = np.diff(pts, axis=0)
    z = land.height(*pts.T)
    for i, step in enumerate(d):
        length = np.hypot(*step)
        if length < 1e-6:
            continue
        n = np.array([-step[1], step[0]]) / length * thick

        def p(k, side, up):
            return [*(pts[k] + n * side), z[k] + (top if up else bottom)]

        a, b = i, i + 1
        m.quad(material, p(a, -1, 0), p(b, -1, 0), p(b, -1, 1), p(a, -1, 1))
        m.quad(material, p(b, 1, 0), p(a, 1, 0), p(a, 1, 1), p(b, 1, 1))
        m.quad(material, p(a, -1, 1), p(b, -1, 1), p(b, 1, 1), p(a, 1, 1))
        m.quad(material, p(b, -1, 0), p(b, 1, 0), p(b, 1, 1), p(b, -1, 1))
        m.quad(material, p(a, 1, 0), p(a, -1, 0), p(a, -1, 1), p(a, 1, 1))


def fence_mesh(fences, land):
    m = Mesh()
    for line in fences:
        strip(m, "Fence", LineString(line), land, -0.2, 1.8, 0.05)
    return m


def water_mesh(water):
    m = Mesh()
    for w in water:
        for t in shapely.constrained_delaunay_triangles(shapely.make_valid(shapely.Polygon(w["sheet"]))).geoms:
            ring = np.array(shapely.geometry.polygon.orient(t).exterior.coords)[:3]
            m.add("Water", [np.column_stack([ring, np.full(3, w["z"])])])
    return m


def deck_mesh(decks):
    m = Mesh()
    for d in decks:
        name = f"Deck{d['kind'].capitalize()}"
        line = np.array(d["line"], float)
        ahead, behind = np.minimum(np.arange(len(line)) + 1, len(line) - 1), np.maximum(np.arange(len(line)) - 1, 0)
        way = line[ahead, :2] - line[behind, :2]
        way /= np.linalg.norm(way, axis=1)[:, None]
        n = np.column_stack([-way[:, 1], way[:, 0], np.zeros(len(line))]) * d["half"]
        left, right = line + n, line - n

        def up(p, h):
            return p + [0, 0, h]

        for i in range(1, len(line)):
            pl, pr, ql, qr = left[i - 1], right[i - 1], left[i], right[i]
            m.quad(name, pr, qr, ql, pl)
            m.quad(name, up(pr, -0.5), up(qr, -0.5), qr, pr)
            m.quad(name, up(ql, -0.5), up(pl, -0.5), pl, ql)
            m.quad(name, up(pl, -0.5), up(ql, -0.5), up(qr, -0.5), up(pr, -0.5))
            if d["kind"] != "pier":
                for p, q in ((pl, ql), (pr, qr)):
                    m.quad(name, p, q, up(q, 0.9), up(p, 0.9))
                    m.quad(name, q, p, up(p, 0.9), up(q, 0.9))
    return m


def cylinder(sides, r0, r1):
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    low, high = np.column_stack([ring * r0, np.zeros(sides + 1)]), np.column_stack([ring * r1, np.ones(sides + 1)])
    out = []
    for i in range(sides):
        out += [[low[i], low[i + 1], high[i + 1]], [low[i], high[i + 1], high[i]]]
        out.append([high[i], high[i + 1], [0, 0, 1]])
    return np.array(out)


def ball(rows=6, sides=10):
    th = np.linspace(0, np.pi, rows + 1)[:, None]
    ph = np.linspace(0, 2 * np.pi, sides + 1)[None]
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) * np.ones_like(ph)], -1)
    out = []
    for j in range(rows):
        for i in range(sides):
            a, b, c, d = v[j, i], v[j + 1, i], v[j + 1, i + 1], v[j, i + 1]
            if j:
                out.append([a, c, d])
            if j < rows - 1:
                out.append([a, b, c])
    return np.array(out)


def noise(n):
    v = np.sin(n * 127.1) * 43758.5453
    return v - np.floor(v)


def tree_meshes(trees, land):
    trunks, crowns = Mesh(), Mesh()
    post, leaf = cylinder(7, 1, 0.6), ball()
    for x, y, tall in trees:
        z = float(land.height(x, y))
        girth = 0.06 + tall * 0.012
        trunks.add("Bark", post * [girth, girth, tall * 0.6 + 0.1] + [x, y, z - 0.1])
        wide = min(tall * 0.3, 3.8) * (0.85 + noise(x + y) * 0.3)
        for k in range(4):
            a = k / 3 * 2 * np.pi + noise(x - y) * 6
            crown = k == 3
            out = 0 if crown else wide * 0.5
            size = wide * 0.8 if crown else wide * (0.62 + noise(x * 4 + k) * 0.2)
            h = tall - size * 0.85 if crown else tall * (0.5 + noise(y * 3 + k) * 0.12)
            crowns.add("Leaves", leaf * [size, size, size * 0.85] + [x + np.cos(a) * out, y + np.sin(a) * out, z + h], leaf)
    return trunks, crowns


def lamp_mesh(lamps, land):
    m = Mesh()
    for x, y in lamps:
        m.add("Metal", cylinder(8, 0.08, 0.05) * [1, 1, 4] + [x, y, float(land.height(x, y))])
    return m


def limits(world, land):
    """Unseen walls: around water, except where a bridge or pier crosses, and at the map edge."""
    decks = unary_union([LineString([p[:2] for p in d["line"]]).buffer(d["half"]) for d in world["decks"]])
    m = Mesh()
    rings = [LineString(r) for w in world["water"] for r in [w["outer"], *w["holes"]]] + [LineString(p) for p in world["pools"]]
    rings.append(box(*[-land.half + EDGE] * 2, *[land.half - EDGE] * 2).exterior)
    for ring in rings:
        rest = LineString(ring.coords).difference(decks)
        for line in getattr(rest, "geoms", [rest]):
            if line.length > 0.05:
                strip(m, "Limit", line, land, -1, 6 if ring is rings[-1] else 2.5, 0.05)
    return m


def start_point(world, land):
    """An open spot on a sidewalk near the centre, facing along it."""
    solid = unary_union([shapely.Polygon(w) for w in world["walls"]] + [LineString(f) for f in world["fences"]])
    best = None
    for shape in world["map"]["walk"]:
        p = shapely.Polygon(shape[0], shape[1:]).representative_point()
        if p.distance(solid) > 2 and (best is None or p.distance(shapely.Point(0, 0)) < best.distance(shapely.Point(0, 0))):
            best = p
    return [round(best.x, 2), round(best.y, 2), round(float(land.height(best.x, best.y)), 2)]


def start_heading(world, start):
    """Direction of the nearest street at the start, as map [east, north], pointing to the middle of the area."""
    here = shapely.Point(start[:2])
    line = min((LineString(s["line"]) for s in world["streets"]), key=here.distance)
    along = line.project(here)
    a, b = line.interpolate(max(along - 5, 0)), line.interpolate(min(along + 5, line.length))
    way = np.array([b.x - a.x, b.y - a.y])
    way /= np.hypot(*way)
    if way @ -np.array(start[:2]) < 0:
        way = -way
    return [round(float(way[0]), 4), round(float(way[1]), 4)]


def main():
    repo = Path(__file__).resolve().parent.parent
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "unreal" / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else repo / "unreal" / "meshes"
    out.mkdir(parents=True, exist_ok=True)
    world, ground, terrain = (json.loads((source / f"{n}.json").read_text()) for n in ("world", "ground", "terrain"))
    land = Land(terrain)
    trunks, crowns = tree_meshes(world["trees"], land)
    probe = Mesh()
    probe.add("Probe", cylinder(4, 0.1, 0.1) * [1, 1, 0.1] + [1, 2, 3])
    meshes = {
        "Ground": ground_mesh(ground), "Curbs": curb_mesh(world["map"]["road"], land),
        "Houses": house_mesh(world["houses"] + world["others"]), "Fences": fence_mesh(world["fences"], land),
        "Water": water_mesh(world["water"]), "Decks": deck_mesh(world["decks"]), "Trunks": trunks, "Crowns": crowns,
        "Lamps": lamp_mesh(world["lamps"], land), "Limits": limits(world, land), "Probe": probe,
    }
    for old in out.glob("SM_*.glb"):
        old.unlink()
    for name, mesh in meshes.items():
        if mesh.count():
            mesh.write(out / f"SM_{name}.glb")
    start = start_point(world, land)
    level = {"name": world["name"], "credit": world["credit"], "start": start, "heading": start_heading(world, start),
             "trees": world["trees"]}
    (out / "level.json").write_text(json.dumps(level, separators=(",", ":")))


if __name__ == "__main__":
    main()
