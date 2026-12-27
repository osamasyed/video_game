"""Download the open map data for one area into a local cache.

Usage: python pipeline/fetch.py [pipeline/area.json] [cache_dir]
"""
import io
import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import requests
from pyproj import Transformer

OVERTURE_THEMES = {
    "buildings": "theme=buildings/type=building/",
    "roads": "theme=transportation/type=segment/",
    "water": "theme=base/type=water/",
    "land": "theme=base/type=land/",
    "land_use": "theme=base/type=land_use/",
    "infrastructure": "theme=base/type=infrastructure/",
}


def bbox_lonlat(area):
    to_utm = Transformer.from_crs(4326, area["utm_epsg"], always_xy=True)
    x, y = to_utm.transform(area["lon"], area["lat"])
    h = area["data_size_m"] / 2
    corners = [to_utm.transform(x + a, y + b, direction="INVERSE") for a in (-h, h) for b in (-h, h)]
    lons, lats = zip(*corners)
    return min(lons), min(lats), max(lons), max(lats)


def fetch_overture(area, cache):
    x0, y0, x1, y1 = bbox_lonlat(area)
    options = {}
    if os.environ.get("HTTPS_PROXY"):
        options["proxy_options"] = os.environ["HTTPS_PROXY"]
    if os.environ.get("SSL_CERT_FILE"):
        options["tls_ca_file_path"] = os.environ["SSL_CERT_FILE"]
    s3 = pafs.S3FileSystem(anonymous=True, region="us-west-2", **options)
    root = f"overturemaps-us-west-2/release/{area['overture_release']}/"
    box = lambda k: pc.field("bbox", k)
    where = (box("xmin") < x1) & (box("xmax") > x0) & (box("ymin") < y1) & (box("ymax") > y0)

    def one(item):
        name, path = item
        rows = ds.dataset(root + path, filesystem=s3, format="parquet").to_table(filter=where).to_pylist()
        (cache / f"{name}.pkl").write_bytes(pickle.dumps(rows))
        return name, len(rows)

    with ThreadPoolExecutor(6) as pool:
        for name, count in pool.map(one, OVERTURE_THEMES.items()):
            print(f"  {name}: {count}")


def fetch_terrain(area, cache):
    def one(url):
        target = cache / url.rsplit("/", 1)[1]
        if not target.exists():
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            target.write_bytes(r.content)
        return target.name

    with ThreadPoolExecutor(4) as pool:
        print("  terrain:", *pool.map(one, area["terrain_urls"]))


def fetch_points(area, cache):
    """Read only the octree nodes of the Entwine point cloud that touch the area."""
    base = area["point_cloud_ept"]
    session = requests.Session()
    get = lambda p: session.get(f"{base}/{p}", timeout=120)
    ept = get("ept.json").json()
    bx0, by0, bz0, bx1, *_ = ept["bounds"]
    size = bx1 - bx0
    to_merc = Transformer.from_crs(4326, 3857, always_xy=True)
    lo = to_merc.transform(*bbox_lonlat(area)[:2])
    hi = to_merc.transform(*bbox_lonlat(area)[2:])

    def touches(key):
        d, i, j, _ = map(int, key.split("-"))
        s = size / 2**d
        return bx0 + i * s < hi[0] and bx0 + (i + 1) * s > lo[0] and by0 + j * s < hi[1] and by0 + (j + 1) * s > lo[1]

    nodes, pending = [], ["0-0-0-0"]
    while pending:
        with ThreadPoolExecutor(16) as pool:
            pages = list(pool.map(lambda k: get(f"ept-hierarchy/{k}.json").json(), pending))
        pending = []
        for page in pages:
            for key, count in page.items():
                if not touches(key):
                    continue
                if count == -1:
                    pending.append(key)
                elif count > 0:
                    nodes.append(key)
    nodes = sorted(set(nodes))

    def read(key):
        las = laspy.read(io.BytesIO(get(f"ept-data/{key}.laz").content))
        x, y = np.asarray(las.x), np.asarray(las.y)
        keep = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
        return np.column_stack([x, y, las.z, las.classification, las.return_number])[keep]

    with ThreadPoolExecutor(16) as pool:
        points = np.concatenate(list(pool.map(read, nodes)))
    to_utm = Transformer.from_crs(3857, area["utm_epsg"], always_xy=True)
    points[:, 0], points[:, 1] = to_utm.transform(points[:, 0], points[:, 1])
    np.save(cache / "points.npy", points.astype("f8"))
    print(f"  laser points: {len(points)} from {len(nodes)} nodes")


if __name__ == "__main__":
    here = Path(__file__).parent
    area = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else here / "area.json").read_text())
    cache = Path(sys.argv[2] if len(sys.argv) > 2 else here / "cache")
    cache.mkdir(parents=True, exist_ok=True)
    print(area["name"])
    fetch_terrain(area, cache)
    fetch_points(area, cache)
    fetch_overture(area, cache)
