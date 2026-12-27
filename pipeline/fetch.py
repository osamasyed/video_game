"""Download the open map data for one area into a local cache.

Usage: python pipeline/fetch.py [pipeline/area.json] [cache_dir]
"""
import json
import os
import pickle
import sys
import time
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


def download(url, target):
    """Download in pieces side by side, since the USGS server is slow per connection."""
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    if target.exists() and target.stat().st_size == size:
        return
    step = 2 << 20

    def piece(start):
        end = min(start + step, size) - 1
        for attempt in range(6):
            try:
                r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(2 * attempt)
        raise RuntimeError(f"Could not download {url} at byte {start}")

    part = target.with_suffix(".part")
    with ThreadPoolExecutor(8) as pool, part.open("wb") as out:
        for content in pool.map(piece, range(0, size, step)):
            out.write(content)
    part.rename(target)


def fetch_points(area, cache):
    """Keep the laser points inside the area, already in the terrain's coordinates."""
    to_utm = Transformer.from_crs(4326, area["utm_epsg"], always_xy=True)
    cx, cy = to_utm.transform(area["lon"], area["lat"])
    half = area["data_size_m"] / 2
    kept = []
    for url in area["point_cloud_urls"]:
        target = cache / url.rsplit("/", 1)[1]
        download(url, target)
        with laspy.open(target) as tile:
            for las in tile.chunk_iterator(4_000_000):
                x, y = np.asarray(las.x), np.asarray(las.y)
                keep = (np.abs(x - cx) < half) & (np.abs(y - cy) < half) & ~np.asarray(las.withheld, bool)
                kept.append(np.column_stack([x, y, las.z, las.classification, las.return_number])[keep])
    points = np.concatenate(kept)
    np.save(cache / "points.npy", points)
    print(f"  laser points: {len(points)}")


if __name__ == "__main__":
    here = Path(__file__).parent
    area = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else here / "area.json").read_text())
    cache = Path(sys.argv[2] if len(sys.argv) > 2 else here / "cache")
    cache.mkdir(parents=True, exist_ok=True)
    print(area["name"])
    fetch_terrain(area, cache)
    fetch_points(area, cache)
    fetch_overture(area, cache)
