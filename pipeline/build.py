"""Turn the cached map data into the files the game loads.

Usage: python pipeline/build.py [pipeline/area.json] [cache_dir] [output_dir]

Writes terrain.json (height grid), ground.json (draped surfaces) and world.json
(houses, trees, fences, collision lines, map outlines). Units are metres. The
origin is the area centre; x runs east and y runs north.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.merge import merge
from scipy import ndimage
from scipy.spatial import Voronoi
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import polygonize, substring, unary_union

CELL = 4.0                # ground mesh cell
GRID = 2.0                # terrain grid spacing
# Half widths read from curb positions in the 2024 terrain scan.
ROAD_HALF = {"residential": 4.4, "secondary": 3.9, "tertiary": 4.0, "unclassified": 5.4, "service": 3.2}
SERVICE_HALF = {"driveway": 2.6, "parking_aisle": 3.0}
STOREY_EAVES = (2.9, 6.0)


class Area:
    def __init__(self, config, cache):
        self.config, self.cache = config, cache
        self.half = config["data_size_m"] / 2
        self.box = box(-self.half, -self.half, self.half, self.half)
        self.to_utm = Transformer.from_crs(4326, config["utm_epsg"], always_xy=True)
        self.origin = self.to_utm.transform(config["lon"], config["lat"])
        self._load_terrain()
        points = np.load(cache / "points.npy")
        points[:, 0] -= self.origin[0]
        points[:, 1] -= self.origin[1]
        self.points = points[np.abs(points[:, :2]).max(1) < self.half]

    def _load_terrain(self):
        cx, cy = self.origin
        margin = self.half + GRID
        files = [rasterio.open(self.cache / u.rsplit("/", 1)[1]) for u in self.config["terrain_urls"]]
        mosaic, _ = merge(files, bounds=(cx - margin, cy - margin, cx + margin, cy + margin))
        raw = mosaic[0].astype(float)
        # Tiles hold "no data" beyond their own edge. Use the nearest real height there.
        missing = ~np.isfinite(raw) | (np.abs(raw) > 9000)
        if missing.any():
            raw = raw[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]
        smooth = ndimage.gaussian_filter(raw, 2)
        res = files[0].res[0]
        self.axis = np.arange(-self.half, self.half + 0.1, GRID)
        cols = (self.axis + margin) / res - 0.5
        gx, gy = np.meshgrid(cols, (margin - self.axis) / res - 0.5)
        self.z = ndimage.map_coordinates(smooth, [gy, gx], order=1, mode="nearest")
        self.base = float(np.median(self.z))
        self.z -= self.base

    def height(self, x, y):
        """Bilinear terrain height, the same formula the game uses."""
        n = len(self.axis)
        u = np.clip((np.asarray(x) + self.half) / GRID, 0, n - 1.001)
        v = np.clip((np.asarray(y) + self.half) / GRID, 0, n - 1.001)
        i, j = u.astype(int), v.astype(int)
        u, v = u - i, v - j
        z = self.z
        return (z[j, i] * (1 - u) + z[j, i + 1] * u) * (1 - v) + (z[j + 1, i] * (1 - u) + z[j + 1, i + 1] * u) * v

    def rows(self, theme):
        out = []
        for row in pickle.loads((self.cache / f"{theme}.pkl").read_bytes()):
            g = shapely.transform(
                shapely.from_wkb(row["geometry"]),
                lambda a: np.column_stack(self.to_utm.transform(a[:, 0], a[:, 1])) - self.origin,
            )
            if g.intersects(self.box):
                out.append((row, g))
        return out


def polygons(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for part in getattr(g, "geoms", []) for p in polygons(part)]


def lines(g):
    if g.is_empty:
        return []
    if g.geom_type in ("LineString", "LinearRing"):
        return [g]
    return [p for part in getattr(g, "geoms", []) for p in lines(part)]


def ring(coords):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in coords]


def name_of(row):
    return (row.get("names") or {}).get("primary")


# ---------------------------------------------------------------- roads

def fill_small_holes(g, limit):
    return unary_union([Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area > limit]) for p in polygons(g)])


def build_surfaces(area, houses, others):
    roads, walks, drives, decks, centre, names = [], [], [], [], [], []
    for row, g in area.rows("roads"):
        kind, sub = row["class"], row["subclass"]
        if sub == "crosswalk":
            continue
        if kind == "footway":
            half = 0.75 if sub == "sidewalk" else 1.1
            walks.append(g.buffer(half))
        else:
            half = SERVICE_HALF.get(sub, ROAD_HALF.get(kind, 3.2))
            (drives if sub == "driveway" else roads).append(g.buffer(half))
            if kind != "service":
                centre.append(g)
                if name_of(row):
                    names.append({"name": name_of(row), "line": ring(g.simplify(0.5).coords)})
        for flag in row["road_flags"] or []:
            if "is_bridge" in flag["values"]:
                a, b = flag["between"] or (0, 1)
                span = shapely.line_interpolate_point(g, [a, b], normalized=True)
                # Run on to solid ground at both ends.
                lo, hi = max(a * g.length - 5, 0), min(b * g.length + 5, g.length)
                deck = substring(g, lo, hi)
                if min(span[0].x, span[1].x) > -area.half and max(abs(deck.bounds[0]), abs(deck.bounds[2]), abs(deck.bounds[1]), abs(deck.bounds[3])) < area.half:
                    # The road mesh stops where the bridge leaves the bank.
                    gap = substring(g, a * g.length, b * g.length)
                    decks.append({"gap": gap.buffer(half + 0.3, cap_style="flat"), "line": deck, "half": half, "kind": "road" if kind != "footway" else "walk"})
    centre = unary_union(centre)
    parking = unary_union([g for r, g in area.rows("infrastructure") if r["class"] == "parking" and polygons(g)])
    piers = [g for r, g in area.rows("infrastructure") if r["class"] == "pier"]
    pitches = unary_union([g for r, g in area.rows("land_use") if r["class"] == "pitch"])
    play = unary_union([g for r, g in area.rows("land_use") if r["class"] == "playground"])
    water, pools = [], []
    for r, g in area.rows("water"):
        if r["class"] == "swimming_pool":
            pools += polygons(g)
        elif polygons(g):
            water += polygons(g)
        elif lines(g):
            water.append(g.buffer(2.5))
    water, pools = unary_union(water), unary_union(pools)

    road = fill_small_holes(unary_union(roads).buffer(2).buffer(-2), 260)
    grass = unary_union([g for r, g in area.rows("land_use") if r["class"] == "grass" and g.area < 500])
    road = unary_union([road, parking.difference(grass)])
    gaps = unary_union([d["gap"] for d in decks])
    road, walk = road.difference(gaps), unary_union(walks).difference(gaps)
    drives += [house["drive"] for house in houses if house.get("drive")]
    drive = unary_union(drives)
    solid = unary_union([built_shape(h) for h in houses + others])
    layers, used = {}, Polygon()
    for key, g in [
        ("water", water), ("pool", pools), ("road", road), ("walk", walk), ("drive", drive.difference(solid)),
        ("pitch", pitches), ("play", play), ("grass", area.box),
    ]:
        g = shapely.make_valid(g).intersection(area.box).difference(used)
        used = unary_union([used, g])
        layers[key] = unary_union(polygons(g))
    return layers, decks, piers, centre, names


def drape(area, surface):
    """Cut a flat shape along the ground grid and triangulate each piece."""
    verts, index, tris = [], {}, []

    def vertex(x, y):
        key = (round(x, 2), round(y, 2))
        if key not in index:
            index[key] = len(verts)
            verts.append(key)
        return index[key]

    def quad(x0, y0, x1, y1):
        a, b, c, d = vertex(x0, y0), vertex(x1, y0), vertex(x1, y1), vertex(x0, y1)
        tris.extend([a, b, c, a, c, d])

    def split(g, x0, y0, n):
        size = n * CELL
        if g.is_empty or g.area < 1e-4:
            return
        if g.area > size * size - 1e-4:
            for i in range(n):
                for j in range(n):
                    quad(x0 + i * CELL, y0 + j * CELL, x0 + (i + 1) * CELL, y0 + (j + 1) * CELL)
            return
        if n == 1:
            # Snapping to the centimetre removes slivers that cannot be triangulated.
            for p in polygons(shapely.set_precision(g, 0.01)):
                for t in shapely.constrained_delaunay_triangles(p).geoms:
                    c = list(shapely.geometry.polygon.orient(t).exterior.coords)[:3]
                    tris.extend(vertex(*q) for q in c)
            return
        m = n // 2
        for i in (0, m):
            for j in (0, m):
                xa, ya, w = x0 + i * CELL, y0 + j * CELL, m * CELL
                split(shapely.intersection(g, box(xa, ya, xa + w, ya + w)), xa, ya, m)

    count = 2 ** int(np.ceil(np.log2(2 * area.half / CELL)))
    split(surface, -area.half, -area.half, count)
    v = np.array(verts, float).reshape(-1, 2)
    return v, np.array(tris, int)


# ---------------------------------------------------------------- houses

def main_angle(shape):
    c = np.array(shape.exterior.coords)
    d = np.diff(c, axis=0)
    length = np.hypot(*d.T)
    angle = np.arctan2(d[:, 1], d[:, 0]) * 4
    return float(np.arctan2((length * np.sin(angle)).sum(), (length * np.cos(angle)).sum()) / 4)


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    xy = np.asarray(xy, float)
    return np.column_stack([xy[:, 0] * c - xy[:, 1] * s, xy[:, 0] * s + xy[:, 1] * c])


def snap_values(values, gap):
    values = np.sort(values)
    groups = np.split(values, np.where(np.diff(values) > gap)[0] + 1)
    return np.array([g.mean() for g in groups])


def square_up(shape):
    """Describe a footprint as grid cells in its own rotated frame."""
    angle = main_angle(shape)
    local = shapely.transform(shape, lambda a: rotate(a, -angle))
    c = np.array(local.simplify(0.4).exterior.coords)[:-1]
    xs, ys = snap_values(c[:, 0], 0.9), snap_values(c[:, 1], 0.9)
    inside = np.zeros((len(ys) - 1, len(xs) - 1), bool)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            cell = box(xs[i], ys[j], xs[i + 1], ys[j + 1])
            inside[j, i] = local.intersection(cell).area > 0.5 * cell.area
    return angle, xs, ys, inside, local


def largest_rectangles(mask):
    """Every rectangle of true cells that cannot be made larger."""
    rows, cols = mask.shape
    found = []
    for j0 in range(rows):
        for j1 in range(j0, rows):
            full = mask[j0:j1 + 1].all(0)
            i = 0
            while i < cols:
                if full[i]:
                    i0 = i
                    while i < cols and full[i]:
                        i += 1
                    up = j0 > 0 and mask[j0 - 1, i0:i].all()
                    down = j1 < rows - 1 and mask[j1 + 1, i0:i].all()
                    if not up and not down:
                        found.append((i0, j0, i, j1 + 1))
                else:
                    i += 1
    return found


def read_roof(local, points, above):
    """Measure one roof from scan points given in the house's own frame.

    Returns the pitch, both eave heights, and the rectangles that rise a storey
    above what a single-storey roof over this footprint would reach.
    """
    res = 0.5
    x0, y0, x1, y1 = local.bounds
    pad = 2
    shape = (int((y1 - y0) / res) + 2 * pad + 1, int((x1 - x0) / res) + 2 * pad + 1)
    ix = ((points[:, 0] - x0) / res).astype(int) + pad
    iy = ((points[:, 1] - y0) / res).astype(int) + pad
    surface = np.full(shape, np.nan)
    order = np.argsort(above)
    surface[iy[order], ix[order]] = above[order]
    gx, gy = np.meshgrid((np.arange(shape[1]) - pad + 0.5) * res + x0, (np.arange(shape[0]) - pad + 0.5) * res + y0)
    mask = shapely.contains_xy(local, gx, gy)
    hole = np.isnan(surface)
    nearest = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
    filled = ndimage.median_filter(surface[tuple(nearest)], 3)

    slope = np.hypot(*np.gradient(filled, res))[ndimage.binary_erosion(mask, iterations=2)]
    slope = slope[(slope > 0.3) & (slope < 1.4)]
    pitch = float(np.clip(np.median(slope), 0.35, 1.1)) if len(slope) > 20 else 0.8

    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    rim = filled[edge]
    low = float(np.median(rim[rim < 4.7])) if (rim < 4.7).sum() > 5 else 3.3
    low = float(np.clip(low - 0.5 * pitch, 2.6, 3.6))

    reach = ndimage.distance_transform_cdt(mask, "chessboard") * res
    over = mask & (filled > low + reach * pitch + 1.3)
    over = ndimage.binary_opening(ndimage.binary_closing(over, iterations=2) & mask, np.ones((6, 6)))
    labels, count = ndimage.label(over)
    rects, eaves = [], []
    for k in range(1, count + 1):
        part = labels == k
        if part.sum() * res * res < 14:
            continue
        # The mask starts a little inside the true wall, so trim outliers and grow back.
        js, is_ = np.where(part)
        i0, i1 = np.percentile(is_, [3, 97])
        j0, j1 = np.percentile(js, [3, 97])
        rects.append([(i0 - pad) * res + x0 - 0.2, (j0 - pad) * res + y0 - 0.2, (i1 - pad + 1) * res + x0 + 0.2, (j1 - pad + 1) * res + y0 + 0.2])
        ring = part & ~ndimage.binary_erosion(part, iterations=2)
        eaves.append(np.percentile(filled[ring], 30) - 0.5 * pitch)
    high = float(np.clip(np.median(eaves), 5.2, 7.0)) if eaves else low + 3.1
    return pitch, low, high, rects


def add_lines(lines_, values, gap=1.1):
    """Add grid lines, reusing one that is already close."""
    out = list(lines_)
    for v in values:
        if out[0] < v < out[-1] and min(abs(v - o) for o in out) > gap:
            out.append(v)
    return np.array(sorted(out))


def build_houses(area, centre):
    # The 2024 scan does not label buildings, so take first returns above head height.
    p = area.points
    height = p[:, 2] - area.base - area.height(p[:, 0], p[:, 1])
    roof = p[np.isin(p[:, 3], (1, 6)) & (p[:, 4] == 1) & (height > 2.0) & (height < 16)]
    tree = shapely.STRtree(shapely.points(roof[:, 0], roof[:, 1]))
    houses, others = [], []
    scanned = []
    for row, g in area.rows("buildings"):
        shape = max(polygons(g), key=lambda p: p.area)
        shape = Polygon(shape.exterior)
        if shape.area < 6 or not area.box.contains(shape):
            continue
        ground = float(np.median(area.height(*np.array(shape.exterior.coords).T)))
        hits = tree.query(shape, "contains")
        above = roof[hits, 2] - area.base - ground
        good = len(hits) / shape.area > 0.5
        house = {"shape": shape, "ground": ground, "scan": bool(good), "mapped": row["height"]}
        angle, xs, ys, inside, local = square_up(shape)
        cells = unary_union([box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j, i in zip(*np.where(inside))])
        overlap = cells.intersection(local).area / cells.union(local).area if inside.any() else 0
        if overlap < 0.8:
            r = local.minimum_rotated_rectangle
            angle += main_angle(r)
            b = shapely.transform(shape, lambda a: rotate(a, -angle)).bounds
            xs, ys, inside = np.array([b[0], b[2]]), np.array([b[1], b[3]]), np.ones((1, 1), bool)
        upper = np.zeros_like(inside)
        house["pitch"], house["eaves"] = 0.8, list(STOREY_EAVES)
        if good and 60 < shape.area < 700:
            frame = shapely.transform(shape, lambda a: rotate(a, -angle))
            pitch, low, high, rects = read_roof(frame, rotate(roof[hits, :2], -angle), above)
            house["pitch"], house["eaves"] = pitch, [low, high]
            for r in rects:
                old_x, old_y, old = xs, ys, inside
                xs, ys = add_lines(xs, r[0::2]), add_lines(ys, r[1::2])
                mid_x, mid_y = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
                inside = old[np.ix_(np.searchsorted(old_y, mid_y) - 1, np.searchsorted(old_x, mid_x) - 1)]
            upper = np.zeros_like(inside)
            for r in rects:
                mid_x, mid_y = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
                upper |= ((mid_x > r[0]) & (mid_x < r[2]))[None] & ((mid_y > r[1]) & (mid_y < r[3]))[:, None] & inside
            scanned.append(shape)
        area_m2 = shape.area
        if area_m2 < 60:
            house["eaves"], house["pitch"] = [2.4, 2.4], 0.5
        elif row["class"] in ("retail",) or area_m2 > 700:
            top = float(np.percentile(above, 60)) if good else 6.0
            house["eaves"], house["pitch"] = [min(max(top, 4.0), 9.0)] * 2, 0.4
        elif not good:
            # Not scanned yet: a steady pick, since mapped heights do not tell storeys apart.
            upper[:] = inside & (int(row["id"][:4], 16) % 3 > 0)
        house["flat"] = area_m2 > 700 and row["class"] == "retail"
        house.update(angle=angle, xs=xs, ys=ys, inside=inside, upper=upper)
        def wing(mask):
            return [[xs[a], ys[b], xs[c], ys[d]] for a, b, c, d in largest_rectangles(mask)
                    if min(xs[c] - xs[a], ys[d] - ys[b]) > 1.2]
        house["high"] = wing(upper)
        house["low"] = []
        for a, b, c, d in largest_rectangles(inside & ~upper):
            r = [xs[a], ys[b], xs[c], ys[d]]
            if min(r[2] - r[0], r[3] - r[1]) < 1.2:
                continue
            # Run a one-storey wing into the taller part, so its roof meets that wall.
            reach = min(r[2] - r[0], r[3] - r[1]) / 2 + 0.5
            if a > 0 and upper[b:d, a - 1].all():
                r[0] -= min(reach, xs[a] - xs[a - 1] - 0.5)
            if c < len(xs) - 1 and upper[b:d, c].all():
                r[2] += min(reach, xs[c + 1] - xs[c] - 0.5)
            if b > 0 and upper[b - 1, a:c].all():
                r[1] -= min(reach, ys[b] - ys[b - 1] - 0.5)
            if d < len(ys) - 1 and upper[d, a:c].all():
                r[3] += min(reach, ys[d + 1] - ys[d] - 0.5)
            house["low"].append(r)
        (houses if 150 < area_m2 < 700 else others).append(house)
    tall = sum(bool(h["high"]) for h in houses)
    print(f"  buildings: {len(houses)} houses ({tall} with an upper storey), {len(others)} others; {len(scanned)} measured from scans")
    return houses, others


def built_shape(house):
    """The squared-up outline the player sees."""
    shape = unary_union([box(*r) for r in house["low"] + house["high"]])
    shape = unary_union([Polygon(p.exterior) for p in polygons(shape)])
    return shapely.transform(shape, lambda a: rotate(a, house["angle"]))


def house_lots(area, houses, others, centre):
    """Estimate driveways and back fences from houses and streets.

    Lot lines are not in the source data, so these are plausible, not surveyed.
    """
    homes = [h for h in houses if h["shape"].distance(centre) < 45]
    for h in homes:
        street = shapely.shortest_line(h["shape"], centre)
        h["front"] = street.length
        direction = np.array(street.coords[1]) - np.array(street.coords[0])
        h["face"] = [float(v) for v in direction / (np.linalg.norm(direction) or 1)]

    # Driveway: straight out from the end of the front wall, as wide as a two-car garage.
    blocked = shapely.STRtree([h["shape"] for h in houses + others])
    everything = [h["shape"] for h in houses + others]
    for h in homes:
        shape, front = h["shape"], h["front"]
        if front >= 40:
            continue
        n = np.array(h["face"])
        side = np.array([-n[1], n[0]])
        c = np.array(shape.exterior.coords)
        across, out = c @ side, c @ n
        front_pts = across[out > out.max() - 4]
        lean = 1 if (int(abs(shape.centroid.x) * 7) % 2) else -1
        options = []
        for way in (lean, -lean):
            edge = front_pts.max() if way > 0 else front_pts.min()
            mid = edge - way * 3.0
            a = mid * side + (out.max() - 5) * n
            b = mid * side + (out.max() + max(front, 4) + 1) * n
            drive = LineString([a, b]).buffer(2.5, cap_style="flat").difference(shape)
            clash = sum(drive.intersection(everything[k]).area for k in blocked.query(drive) if everything[k] is not shape)
            clash += sum(drive.intersection(o["drive"]).area for o in homes if o is not h and o.get("drive") and o["shape"].distance(shape) < 30)
            options.append((clash, len(options), drive))
        h["drive"] = min(options)[2].difference(unary_union([built_shape(h)] + [everything[k] for k in blocked.query(min(options)[2])]))

    return yard_fences(area, homes, others, centre)


def yard_fences(area, homes, others, centre):
    """Fence every back yard as one closed shape.

    Yards share their lot lines, so neighbours get a single fence, and each
    yard is closed off to the house on both sides, level with its front rooms.
    """
    streets = centre.buffer(ROAD_HALF["residential"] + 3)
    paved = unary_union(
        [g.buffer(0.75 + 0.5) for r, g in area.rows("roads") if r["class"] == "footway" and r["subclass"] == "sidewalk"]
        + [g.buffer(2.2) for r, g in area.rows("roads") if r["class"] == "footway" and r["subclass"] != "sidewalk"]
        + [g.buffer(SERVICE_HALF.get(r["subclass"], ROAD_HALF.get(r["class"], 3.2)) + 1) for r, g in area.rows("roads") if r["class"] != "footway"]
        + [h["drive"].buffer(0.3) for h in homes if h.get("drive")])
    keepout = unary_union([paved, streets] + [g.buffer(2) for r, g in area.rows("water") if r["class"] != "swimming_pool"] + [o["shape"].buffer(3) for o in others if o["shape"].area > 60])

    solids = [built_shape(h) for h in homes]
    points, owner = [], []
    for k, solid in enumerate(solids):
        for p in polygons(solid):
            for q in p.exterior.segmentize(1.5).coords[:-1]:
                points.append(q)
                owner.append(k)
    # Lot lines run midway between neighbours: Voronoi edges with a different house on each side.
    owner = np.array(owner + [-1] * 4)
    far = 20 * area.half
    grid = Voronoi(np.array(points + [(-far, 0), (far, 0), (0, -far), (0, far)]))
    midway = [LineString(grid.vertices[v]) for (p, q), v in zip(grid.ridge_points, grid.ridge_vertices) if owner[p] != owner[q] and min(v) >= 0]
    lots_all = list(polygonize(unary_union(midway + [area.box.buffer(30).exterior])))
    lot_tree = shapely.STRtree(lots_all)
    parts = {}
    for k, solid in enumerate(solids):
        inner = max(polygons(solid), key=lambda p: p.area).representative_point()
        parts[k] = lots_all[lot_tree.query(inner, "intersects")[0]]
    # Reach 9 m behind each house, and join yards that would leave a narrow strip between them.
    reach = unary_union([s.buffer(9, join_style="mitre", mitre_limit=2) for s in solids])
    reach = reach.buffer(7, join_style="mitre", mitre_limit=2).buffer(-7, join_style="mitre", mitre_limit=2)
    order = sorted(parts)
    lots = [shapely.intersection(parts[k], reach, grid_size=0.01) for k in order]
    lots = [max(polygons(g), key=lambda p: p.area) for g in lots]
    # Straighten shared lines together, so they still match on both sides.
    lots = shapely.coverage_simplify(np.array(lots), 2.5, simplify_boundary=True)

    yards = {}
    for k, lot in zip(order, lots):
        h, solid = homes[k], solids[k]
        n = np.array(h["face"])
        side = np.array([-n[1], n[0]])
        c = np.vstack([np.array(p.exterior.coords) for p in polygons(solid)])
        line = (c @ n).max() - 4.5
        behind = Polygon([line * n + 2000 * side, line * n - 2000 * side, (line - 400) * n - 2000 * side, (line - 400) * n + 2000 * side])
        yard = lot.intersection(behind).difference(keepout)
        # Drop thin tongues, then keep the piece that wraps the house.
        yard = yard.buffer(-0.6, join_style="mitre").buffer(0.6, join_style="mitre").intersection(yard)
        pieces = [p for p in polygons(yard) if p.intersects(solid)]
        if pieces:
            yards[k] = Polygon(max(pieces, key=lambda p: p.area).exterior)
    solid = unary_union(solids + [o["shape"] for o in others])
    edges = unary_union([y.exterior for y in yards.values()])
    # Where two yards nearly touch, one fence serves both.
    edges = shapely.set_precision(edges, 0.05)
    fences = lines(shapely.line_merge(edges.difference(solid.buffer(0.02))))
    # A stub under a metre between two walls is not worth a fence.
    return [f for f in fences if f.length > 1 or f.boundary.distance(solid) > 0.1]


# ---------------------------------------------------------------- trees

def build_trees(area, solid, paved, water, fences):
    p = area.points
    ground = area.height(p[:, 0], p[:, 1])
    h = p[:, 2] - area.base - ground
    veg = np.isin(p[:, 3], (1, 4, 5)) & (h > 2.2) & (h < 28)
    res = 0.5
    n = int(2 * area.half / res)
    top = np.zeros((n, n))
    ix = np.clip(((p[veg, 0] + area.half) / res).astype(int), 0, n - 1)
    iy = np.clip(((p[veg, 1] + area.half) / res).astype(int), 0, n - 1)
    np.maximum.at(top, (iy, ix), h[veg])
    # Wires and poles are narrower than a crown, and roofs and awnings are smooth.
    crown = ndimage.binary_opening(ndimage.binary_closing(top > 0), np.ones((4, 4)))
    rough = ndimage.uniform_filter(np.abs(top - ndimage.median_filter(top, 5)), 7)
    top[~crown | (rough < 0.12)] = 0
    smooth = ndimage.gaussian_filter(ndimage.maximum_filter(top, 3), 1.6)
    peaks = (smooth == ndimage.maximum_filter(smooth, 9)) & (smooth > 2.0)
    density = ndimage.uniform_filter((top > 0).astype(float), 7)
    blocked = unary_union([solid.buffer(1.3), paved.buffer(0.4), water])
    shapely.prepare(blocked)
    trees = []
    for j, i in zip(*np.where(peaks & (density > 0.12))):
        x, y = (i + 0.5) * res - area.half, (j + 0.5) * res - area.half
        if not blocked.intersects(Point(x, y)):
            tall = float(ndimage.maximum(top[max(j - 4, 0):j + 5, max(i - 4, 0):i + 5]))
            # Anything taller here is a pylon or mast.
            if tall < 20:
                trees.append([x, y, tall])
    scanned = len(trees)
    known = shapely.STRtree([Point(t[:2]) for t in trees]) if trees else None
    for row, g in area.rows("land"):
        if row["class"] == "tree" and area.box.contains(g) and not blocked.intersects(g):
            if known is None or not len(known.query(g.buffer(3.5), "intersects")):
                trees.append([g.x, g.y, 6.0 + (int(row["id"][:3], 16) % 30) / 10])
    print(f"  trees: {scanned} from scans, {len(trees) - scanned} from the map")
    # Fences are estimated, so step a trunk aside where one runs through it.
    boards = unary_union(fences)
    shapely.prepare(boards)
    for t in trees:
        spot = Point(t[:2])
        if boards.distance(spot) < 0.6:
            near = shapely.shortest_line(boards, spot).coords[0]
            way = np.array(t[:2]) - near
            size = np.hypot(*way)
            way = way / size if size > 1e-6 else np.array([1.0, 0.0])
            for sign in (1, -1):
                moved = near + sign * 0.8 * way
                if boards.distance(Point(moved)) > 0.5 and not blocked.contains(Point(moved)):
                    t[:2] = moved
                    break
    return [[round(float(v), 2) for v in t] for t in trees]


# ---------------------------------------------------------------- output

def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"  {path.name}: {path.stat().st_size / 1024:.0f} KB")


def main():
    here = Path(__file__).parent
    config = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else here / "area.json").read_text())
    cache = Path(sys.argv[2] if len(sys.argv) > 2 else here / "cache")
    out = Path(sys.argv[3] if len(sys.argv) > 3 else here.parent / "web" / "data")
    out.mkdir(parents=True, exist_ok=True)
    area = Area(config, cache)
    print(config["name"])

    streets = unary_union([g for r, g in area.rows("roads") if r["class"] in ("residential", "unclassified", "tertiary")])
    houses, others = build_houses(area, streets)
    fences = house_lots(area, houses, others, streets)
    layers, decks, piers, _, names = build_surfaces(area, houses, others)
    hard = unary_union([layers["road"], layers["walk"]] + [h["drive"] for h in houses if h.get("drive")])
    yards = unary_union(fences).buffer(2.5)
    for row, g in area.rows("infrastructure"):
        if row["class"] in ("fence", "wall", "hedge"):
            for line in lines(g if lines(g) else g.boundary):
                # Leave an opening wherever a path or street passes through, and skip what a yard fence already covers.
                fences += [p for p in lines(line.intersection(area.box).difference(unary_union([hard, yards]))) if p.length > 2]
    solid = unary_union([built_shape(h) for h in houses + others])
    trees = build_trees(area, solid, hard, layers["water"], fences)

    # Water sits level; the ground under it is pushed down.
    levels = []
    for p in polygons(layers["water"]):
        edge = np.array(p.exterior.segmentize(4).coords)
        levels.append({"shape": p, "level": float(np.percentile(area.height(*edge.T), 20)) + 0.05})

    ground = {}
    for key, g in layers.items():
        if key == "water":
            continue
        v, t = drape(area, g)
        z = area.height(v[:, 0], v[:, 1]) if len(v) else np.zeros(0)
        ground[key] = {"xy": (v * 100).round().astype(int).ravel().tolist(), "z": (z * 100).round().astype(int).tolist(), "tri": t.tolist()}
        print(f"  {key}: {g.area:.0f} m2, {len(t) // 3} triangles")

    def deck_out(line, half, kind):
        pts = np.array(line.segmentize(4).coords)
        z = area.height(pts[:, 0], pts[:, 1])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        level = np.interp(s, [0, s[-1]], [z[0], z[-1]])
        return {"line": [[round(float(a), 2), round(float(b), 2), round(float(c) + 0.06, 2)] for (a, b), c in zip(pts, level)], "half": half, "kind": kind}

    deck_list = [deck_out(d["line"], d["half"] + (0.4 if d["kind"] == "road" else 0.2), d["kind"]) for d in decks]
    for g in piers:
        line = g if g.geom_type == "LineString" else None
        if line is None:
            r = np.array(g.minimum_rotated_rectangle.exterior.coords)
            e = np.hypot(*np.diff(r, axis=0).T)
            k = int(np.argmin(e[:2]))
            line, half = LineString([(r[k] + r[k + 1]) / 2, (r[(k + 2) % 4] + r[(k + 3) % 4]) / 2]), e[k] / 2
        else:
            half = 1.2
        pts = np.array(line.coords)
        top = float(max(area.height(pts[:, 0], pts[:, 1])))
        deck_list.append({"line": [[round(float(a), 2), round(float(b), 2), round(top + 0.12, 2)] for a, b in line.segmentize(4).coords], "half": round(float(half), 2), "kind": "pier"})

    def house_out(h):
        fields = {k: h[k] for k in ("angle", "ground", "pitch")}
        fields = {k: round(float(v), 3) for k, v in fields.items()}
        fields.update(low=[[round(float(v), 2) for v in r] for r in h["low"]], high=[[round(float(v), 2) for v in r] for r in h["high"]],
                      eaves=[round(float(v), 2) for v in h["eaves"]], flat=bool(h["flat"]))
        if "face" in h:
            fields["face"] = [round(v, 3) for v in h["face"]]
        return fields

    # Collision outlines use the squared-up walls the player sees.
    walls = []
    for h in houses + others:
        for p in polygons(unary_union([box(*r) for r in h["low"] + h["high"]])):
            walls.append(ring(rotate(np.array(p.exterior.coords), h["angle"])))

    lamps = [ring(g.coords)[0] for r, g in area.rows("infrastructure") if r["class"] == "street_lamp" and g.geom_type == "Point"]
    world = {
        "name": config["name"],
        "half": area.half,
        "play": config["play_size_m"] / 2,
        "houses": [house_out(h) for h in houses],
        "others": [house_out(h) for h in others],
        "walls": walls,
        "fences": [ring(f.coords) for f in fences],
        "trees": trees,
        "lamps": lamps,
        "water": [{"sheet": ring(w["shape"].buffer(1.5).exterior.coords), "outer": ring(w["shape"].exterior.coords), "holes": [ring(i.coords) for i in w["shape"].interiors], "z": round(w["level"], 2)} for w in levels],
        "pools": [ring(p.exterior.coords) for p in polygons(layers["pool"])],
        "decks": deck_list,
        "streets": names,
        "map": {k: [[ring(p.exterior.coords)] + [ring(i.coords) for i in p.interiors] for p in polygons(layers[k].simplify(0.3))] for k in ("road", "walk", "drive", "pitch", "play")},
        "credit": "Map data © OpenStreetMap contributors, Overture Maps Foundation, Microsoft. Terrain and laser scans: USGS 3D Elevation Program.",
    }
    write(out / "world.json", world)
    write(out / "ground.json", ground)
    write(out / "terrain.json", {"half": area.half, "step": GRID, "n": len(area.axis), "cm": (area.z * 100).round().astype(int).ravel().tolist()})
    files = ("world.json", "ground.json", "terrain.json")
    write(out / "manifest.json", {f: (out / f).stat().st_size for f in files})
    counts = {k: len(world[k]) for k in ("houses", "others", "fences", "trees", "decks", "streets", "water")}
    print("  " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
