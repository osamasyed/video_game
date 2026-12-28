"""Model the houses on one street in detail, on top of the plain neighborhood.

Usage: python unreal/detail_houses.py "Gowanhill" [data_dir] [mesh_dir]

Positions, outlines, eave heights and roof pitch come from the map and laser
scans. Windows, doors, garages, gables, brick colors and planting are typical
of the area and are not copies of the real houses. Run export_meshes.py first:
this rewrites SM_Houses.glb without the detailed houses, and adds
SM_StreetHouses.glb and street.json (shrub and mailbox positions, lawn area).
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from export_meshes import Land, Mesh, cylinder, house_mesh

UP = np.array([0, 0, 1.0])
BRICKS, ROOFS, DOORS, GARAGES = 5, 3, 3, 2


def outline(rects):
    """Outer walls of some rectangles as (start, end) pairs, anticlockwise."""
    shape = unary_union([box(*r).buffer(0.02, join_style="mitre") for r in rects]).buffer(-0.02, join_style="mitre")
    edges = []
    for p in getattr(shape, "geoms", [shape]):
        ring = np.array(shapely.geometry.polygon.orient(Polygon(p.exterior).simplify(0.05)).exterior.coords)
        edges += [(ring[i], ring[i + 1]) for i in range(len(ring) - 1) if np.hypot(*(ring[i + 1] - ring[i])) > 0.05]
    return shape, edges


class House:
    def __init__(self, mesh, data, seed):
        self.m, self.h = mesh, data
        self.pick = np.random.default_rng(seed)
        self.c, self.s = np.cos(data["angle"]), np.sin(data["angle"])
        face = np.array(data["face"])
        self.front = np.array([face[0] * self.c + face[1] * self.s, -face[0] * self.s + face[1] * self.c])
        self.brick = f"Brick{self.pick.integers(BRICKS)}"
        self.roof = f"Shingle{self.pick.integers(ROOFS)}"
        self.accent = "Stone" if self.pick.random() < 0.45 else self.brick
        self.shrubs = []

    def at(self, p):
        x, y, z = p
        return [x * self.c - y * self.s, x * self.s + y * self.c, self.h["ground"] + z]

    def quad(self, material, *corners):
        self.m.quad(material, *[self.at(p) for p in corners])

    def panel(self, material, wall, x0, x1, z0, z1, out, back=0.0):
        """A block standing on a wall, from `back` to `out` metres in front of it."""
        a, along, normal = wall

        def p(x, z, d):
            return np.array([*(a + along * x + normal * d), z])

        self.quad(material, p(x0, z0, out), p(x1, z0, out), p(x1, z1, out), p(x0, z1, out))
        if out > back:
            self.quad(material, p(x0, z0, back), p(x0, z0, out), p(x0, z1, out), p(x0, z1, back))
            self.quad(material, p(x1, z0, out), p(x1, z0, back), p(x1, z1, back), p(x1, z1, out))
            self.quad(material, p(x0, z1, out), p(x1, z1, out), p(x1, z1, back), p(x0, z1, back))
            self.quad(material, p(x0, z0, back), p(x1, z0, back), p(x1, z0, out), p(x0, z0, out))

    def frame(self, material, wall, x0, x1, z0, z1, width, out, bottom=True):
        self.panel(material, wall, x0 - width, x0, z0 - (width if bottom else 0), z1 + width, out)
        self.panel(material, wall, x1, x1 + width, z0 - (width if bottom else 0), z1 + width, out)
        self.panel(material, wall, x0, x1, z1, z1 + width, out)
        if bottom:
            self.panel(material, wall, x0, x1, z0 - width, z0, out)

    def window(self, wall, middle, sill, width, height, front):
        x0, x1, z0, z1 = middle - width / 2, middle + width / 2, sill, sill + height
        self.panel("Glass", wall, x0, x1, z0, z1, 0.012)
        self.frame("Trim", wall, x0, x1, z0, z1, 0.06, 0.05)
        self.panel("Trim", wall, x0, x1, (z0 + z1) / 2 - 0.025, (z0 + z1) / 2 + 0.025, 0.035)
        if width > 1.3:
            self.panel("Trim", wall, middle - 0.04, middle + 0.04, z0, z1, 0.04)
        if front:
            for x in np.arange(x0 + 0.3, x1 - 0.15, 0.3):
                self.panel("Trim", wall, x - 0.01, x + 0.01, (z0 + z1) / 2, z1, 0.025)
            # A soldier course above and a sloping brick sill below.
            self.panel(f"{self.brick}Course", wall, x0 - 0.1, x1 + 0.1, z1 + 0.06, z1 + 0.27, 0.03)
        self.panel(f"{self.brick}Course", wall, x0 - 0.1, x1 + 0.1, z0 - 0.15, z0 - 0.06, 0.075)

    def garage(self, wall, middle):
        x0, x1, top = middle - 2.44, middle + 2.44, 2.2
        look = f"Garage{self.pick.integers(GARAGES)}"
        for row in range(4):
            z0 = row * top / 4 + 0.01
            self.panel(look, wall, x0, x1, z0, z0 + top / 4 - 0.02, 0.015)
            for k in range(8):
                x = x0 + (k + 0.5) * (x1 - x0) / 8
                self.panel("Glass" if row == 3 else look, wall, x - 0.24, x + 0.24, z0 + 0.09, z0 + top / 4 - 0.11, 0.03)
        self.frame("Trim", wall, x0, x1, 0, top, 0.11, 0.06, bottom=False)
        self.panel(f"{self.brick}Course", wall, x0 - 0.12, x1 + 0.12, top + 0.11, top + 0.33, 0.04)
        for x in (x0 - 0.38, x1 + 0.38):
            self.panel("Metal", wall, x - 0.07, x + 0.07, 1.75, 2.1, 0.16)

    def door(self, wall, middle):
        x0, x1, top = middle - 0.5, middle + 0.5, 2.35
        self.panel(f"Door{self.pick.integers(DOORS)}", wall, x0, x1, 0.12, top, 0.02)
        self.panel("Glass", wall, x0 + 0.2, x1 - 0.2, 1.1, top - 0.2, 0.03)
        self.panel("Metal", wall, x0 + 0.06, x0 + 0.1, 0.95, 1.25, 0.08)
        for a, b in ((x0 - 0.42, x0 - 0.08), (x1 + 0.08, x1 + 0.42)):
            self.panel("Glass", wall, a, b, 0.4, top, 0.012)
        self.frame("Trim", wall, x0 - 0.42, x1 + 0.42, 0.12, top, 0.09, 0.06, bottom=False)
        self.panel("Concrete", wall, x0 - 0.7, x1 + 0.7, -0.6, 0.1, 1.5)
        self.panel("Metal", wall, x1 + 0.62, x1 + 0.76, 1.7, 2.05, 0.15)

    def path(self, wall, middle, reach):
        """A front walk from the step, cut off where the public sidewalk starts."""
        a, along, normal = wall
        start = a + along * middle + normal * 1.4
        return LineString([self.at([*start, 0])[:2], self.at([*(start + normal * reach), 0])[:2]])

    def build(self, drive):
        h = self.h
        low_eave, high_eave = h["eaves"]
        everything, ground_edges = outline(h["low"] + h["high"])
        upper, upper_edges = outline(h["high"]) if h["high"] else (Polygon(), [])
        local_drive = shapely.transform(drive, lambda a: np.column_stack([a[:, 0] * self.c + a[:, 1] * self.s, -a[:, 0] * self.s + a[:, 1] * self.c]))
        lower = unary_union([box(*r) for r in h["low"]])
        tall_only = upper.difference(lower.buffer(0.01)) if h["low"] else upper
        walls = []
        for a, b in ground_edges:
            length = np.hypot(*(b - a))
            along = (b - a) / length
            normal = np.array([along[1], -along[0]])
            middle = Point((a + b) / 2 - normal * 0.3)
            tall = bool(h["high"]) and upper.buffer(0.05).contains(middle)
            walls.append((a, along, normal, length, tall))
            self.quad("Concrete", [*a, -0.8], [*b, -0.8], [*b, 0.05], [*a, 0.05])
            self.quad(self.brick, [*a, 0.05], [*b, 0.05], [*b, high_eave if tall else low_eave], [*a, high_eave if tall else low_eave])
        for a, b in upper_edges:
            self.quad(self.brick, [*a, low_eave - 0.5], [*b, low_eave - 0.5], [*b, high_eave], [*a, high_eave])
        self.openings(walls, local_drive, low_eave)
        self.upper_windows(upper_edges, lower.difference(upper) if h["high"] else lower, low_eave, high_eave)
        gable = self.pick.random() < 0.65
        for rects, eave in ((h["low"], low_eave), (h["high"], high_eave)):
            outer = unary_union([box(*r) for r in rects]) if rects else None
            for r in rects:
                self.hip(r, eave, outer, gable)
        return tall_only

    def openings(self, walls, drive, low_eave):
        fronts = [w for w in walls if w[2] @ self.front > 0.8]
        taken = {}
        # The garage goes where the driveway meets the house.
        best = None
        for i, (a, along, normal, length, _) in enumerate(walls):
            if length < 5.3:
                continue
            gap = LineString([a, a + along * length]).distance(drive)
            if gap < 1.5 and (best is None or normal @ self.front > walls[best][2] @ self.front):
                best = i
        if best is not None and walls[best][2] @ self.front > 0.6:
            a, along, normal, length, _ = walls[best]
            centre = np.array(drive.centroid.coords[0]) if not drive.is_empty else a
            middle = float(np.clip((centre - a) @ along, 2.65, length - 2.65))
            self.garage((a, along, normal), middle)
            taken[best] = [(middle - 2.7, middle + 2.7)]
        # The front door takes the widest free stretch of front wall.
        spans = []
        for i, w in enumerate(walls):
            if w[2] @ self.front <= 0.8:
                continue
            free = [(0.0, w[3])]
            for x0, x1 in taken.get(i, []):
                free = [(p, q) for a, b in free for p, q in ((a, min(b, x0)), (max(a, x1), b)) if q > p]
            spans += [(q - p, i, p, q) for p, q in free]
        self.walkway = None
        spans.sort(reverse=True)
        if spans and spans[0][0] > 2.3:
            size, i, p, q = spans[0]
            a, along, normal, length, _ = walls[i]
            near = 1.2 if best == i and taken[i][0][1] <= p + 0.01 else size - 1.2
            middle = p + near if size > 3.2 else (p + q) / 2
            self.door((a, along, normal), middle)
            self.walkway = self.path((a, along, normal), middle, 14)
            taken.setdefault(i, []).append((middle - 1.25, middle + 1.25))
        for i, (a, along, normal, length, _) in enumerate(walls):
            wall, front = (a, along, normal), normal @ self.front > 0.8
            side = abs(normal @ self.front) < 0.5
            free = [(0.45, length - 0.45)]
            for x0, x1 in taken.get(i, []):
                free = [(p, q) for u, v in free for p, q in ((u, min(v, x0)), (max(u, x1), v)) if q > p]
            for p, q in free:
                if q - p < 1.3:
                    continue
                if side:
                    count, width, height, sill = max(int((q - p) // 6), 1 if q - p > 3 else 0), 0.9, 1.2, 1.1
                else:
                    count, width, height, sill = max(int((q - p) // 2.9), 1), min(1.75, q - p - 0.3), 1.65, 0.65
                for k in range(count):
                    self.window(wall, p + (k + 0.5) * (q - p) / count, sill, width, height, front)
                if front:
                    self.shrubs += [self.at([*(a + along * x + normal * 0.75), 0])[:2] for x in np.arange(p, q, 0.95)]

    def upper_windows(self, edges, lower, low_eave, high_eave):
        for a, b in edges:
            length = np.hypot(*(b - a))
            if length < 2:
                continue
            along = (b - a) / length
            normal = np.array([along[1], -along[0]])
            front, side = normal @ self.front > 0.8, abs(normal @ self.front) < 0.5
            count = max(int(length // (7 if side else 3.4)), 1)
            width, height = (0.8, 1.0) if side else (min(1.5, length - 0.8), 1.45)
            for k in range(count):
                x = (k + 0.5) * length / count
                # Skip windows that a lower roof would cover.
                if not lower.is_empty and lower.distance(Point(a + along * x + normal * 0.7)) < width / 2:
                    continue
                self.window((a, along, normal), x, high_eave - 0.45 - height, width, height, front)

    def hip(self, rect, eave, outer, gable):
        """A hipped roof with fascia and soffit. A wing that points at the street may end in a gable."""
        x0, y0, x1, y1 = rect
        o, pitch, h = 0.42, self.h["pitch"], self.h
        ax, ay, bx, by = x0 - o, y0 - o, x1 + o, y1 + o
        wide = bx - ax > by - ay
        run = min(bx - ax, by - ay) / 2
        low, top = eave - o * pitch + 0.12, eave - o * pitch + 0.12 + run * pitch
        # Work along the ridge: u runs along it and v across it.
        u0, u1, v0, v1 = (ax, bx, ay, by) if wide else (ay, by, ax, bx)
        mid = (v0 + v1) / 2

        def p(u, v, z):
            return [u, v, z] if wide else [v, u, z]

        def face(material, *corners):
            pts = [np.array(q, float) for q in corners]
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            want = face.out
            if n @ want < 0:
                pts.reverse()
            pts = [self.at(q) for q in pts]
            self.m.add(material, [[pts[0], pts[k], pts[k + 1]] for k in range(1, len(pts) - 1)])

        ends = {}
        for sign, u in ((-1, u0), (1, u1)):
            direction = np.array(p(sign, 0, 0)[:2], float)
            at_edge = Point(p(u + sign * 0.3, mid, 0)[:2])
            open_end = outer.distance(at_edge) > 0.6
            ends[sign] = gable and open_end and direction @ self.front > 0.8 and 2.6 < 2 * run < 9.5 and run < (u1 - u0) / 2 - 0.2
        r0 = u0 + (0 if ends[-1] else run)
        r1 = u1 - (0 if ends[1] else run)
        for sign, v in ((-1, v0), (1, v1)):
            face.out = np.array(p(0, sign, 1.0), float)
            face(self.roof, p(u0, v, low), p(u1, v, low), p(r1, mid, top), p(r0, mid, top))
            face.out = np.array(p(0, sign, 0), float)
            face("Trim", p(u0, v, low - 0.2), p(u1, v, low - 0.2), p(u1, v, low), p(u0, v, low))
        for sign, u, r in ((-1, u0, r0), (1, u1, r1)):
            face.out = np.array(p(sign, 0, 0.2), float)
            if ends[sign]:
                wall = u - sign * o
                face(self.accent, p(wall, v0 + o, eave - 0.05), p(wall, v1 - o, eave - 0.05), p(wall, v1 - o, eave + 0.12), p(wall, mid, top), p(wall, v0 + o, eave + 0.12))
                face.out = -face.out
                face(self.accent, p(wall, v0 + o, eave - 0.05), p(wall, v1 - o, eave - 0.05), p(wall, v1 - o, eave + 0.12), p(wall, mid, top), p(wall, v0 + o, eave + 0.12))
                face.out = -face.out
                # Sloping trim boards along the edge of the gable.
                for v in (v0, v1):
                    face("Trim", p(u, v, low - 0.2), p(u, mid, top - 0.2), p(u, mid, top), p(u, v, low))
                    face.out = np.array(p(0, 0, -1), float)
                    face("Trim", p(u, v, low - 0.02), p(u, mid, top - 0.02), p(wall, mid, top - 0.02), p(wall, v, low - 0.02))
                    face.out = np.array(p(sign, 0, 0.2), float)
            else:
                face(self.roof, p(u, v0, low), p(u, v1, low), p(r, mid, top))
                face("Trim", p(u, v0, low - 0.2), p(u, v1, low - 0.2), p(u, v1, low), p(u, v0, low))
        face.out = -UP
        face("Trim", p(u0, v0, low - 0.2), p(u1, v0, low - 0.2), p(u1, v1, low - 0.2), p(u0, v1, low - 0.2))


def on_street(world, name):
    """Houses whose nearest street is the one asked for."""
    mine = unary_union([LineString(s["line"]) for s in world["streets"] if name in s["name"]])
    rest = unary_union([LineString(s["line"]) for s in world["streets"] if name not in s["name"]])
    if mine.is_empty:
        raise SystemExit(f"No street called {name}")
    walls = [Polygon(w) for w in world["walls"]]
    chosen = [i for i in range(len(world["houses"])) if "face" in world["houses"][i] and walls[i].distance(mine) < min(35, walls[i].distance(rest))]
    return mine, chosen


def main():
    repo = Path(__file__).resolve().parent
    name = sys.argv[1] if len(sys.argv) > 1 else "Gowanhill"
    source = Path(sys.argv[2]) if len(sys.argv) > 2 else repo / "data"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else repo / "meshes"
    world, terrain = (json.loads((source / f"{n}.json").read_text()) for n in ("world", "terrain"))
    land = Land(terrain)
    street, chosen = on_street(world, name)
    layer = {k: unary_union([shapely.make_valid(Polygon(p[0], p[1:])) for p in world["map"][k]]) for k in ("road", "walk", "drive")}
    paved = unary_union(list(layer.values()))
    built = unary_union([Polygon(w) for w in world["walls"]])
    mesh, shrubs, boxes = Mesh(), [], []
    for i in chosen:
        h = world["houses"][i]
        wall = Polygon(world["walls"][i])
        near = layer["drive"].intersection(wall.buffer(6))
        parts = [g for g in getattr(near, "geoms", [near]) if g.distance(wall) < 0.6]
        drive = max(parts, key=lambda g: g.area) if parts else Polygon()
        house = House(mesh, h, 1000 + i)
        house.build(drive)
        if house.walkway is not None:
            # Lay the front walk up to the sidewalk or driveway.
            walk = house.walkway.difference(paved.buffer(-0.05))
            walk = min(getattr(walk, "geoms", [walk]), key=lambda g: g.distance(Point(house.walkway.coords[0])))
            if walk.length > 0.5 and walk.length < 13.5:
                pts = np.array(walk.segmentize(1.5).coords)
                way = (pts[-1] - pts[0]) / np.hypot(*(pts[-1] - pts[0]))
                side = np.array([-way[1], way[0]]) * 0.6
                z = land.height(*pts.T) + 0.03
                for k in range(1, len(pts)):
                    p, q = pts[k - 1], pts[k]
                    mesh.quad("Concrete", [*(p - side), z[k - 1]], [*(q - side), z[k]], [*(q + side), z[k]], [*(p + side), z[k - 1]])
                paved = unary_union([paved, walk.buffer(0.7)])
        shrubs += [p for p in house.shrubs if paved.distance(Point(p)) > 0.35 and built.distance(Point(p)) > 0.3]
        if not drive.is_empty:
            # A mailbox by the curb, beside the driveway.
            face = np.array(h["face"])
            curb = shapely.shortest_line(drive.centroid, layer["road"]).coords[1]
            spot = np.array(curb) - face * 0.45 + np.array([-face[1], face[0]]) * 3.3
            if paved.distance(Point(spot)) > 0.2:
                boxes.append(spot)
    for x, y in boxes:
        z = float(land.height(x, y))
        mesh.add("MailboxBrick", cylinder(4, 0.33, 0.33) * [1, 1, 1.25] + [x, y, z - 0.1])
        mesh.add("Concrete", cylinder(4, 0.4, 0.4) * [1, 1, 0.08] + [x, y, z + 1.15])
    mesh.write(out / "SM_StreetHouses.glb")
    house_mesh([h for i, h in enumerate(world["houses"]) if i not in set(chosen)] + world["others"]).write(out / "SM_Houses.glb")
    zone = street.buffer(60)
    lawn = zone.difference(unary_union([paved, built, unary_union([Polygon(w["outer"]) for w in world["water"]])]))
    area = [[np.round(np.array(r.coords), 2).tolist() for r in (p.exterior, *p.interiors)] for p in getattr(lawn, "geoms", [lawn]) if p.area > 1]
    trees = [t for t in world["trees"] if zone.contains(Point(t[:2]))]
    data = {"street": name, "houses": len(chosen), "shrubs": [[round(float(x), 2), round(float(y), 2), round(float(land.height(x, y)), 2)] for x, y in shrubs],
            "trees": [[*t[:2], round(float(land.height(*t[:2])), 2), t[2]] for t in trees], "lawn": area}
    (out / "street.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"  {name}: {len(chosen)} houses, {len(shrubs)} shrubs, {len(boxes)} mailboxes, {len(trees)} trees")


if __name__ == "__main__":
    main()
