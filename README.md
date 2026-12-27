# Aliana walk

A browser game where you walk a character through the streets around the
Westmoor Club in Aliana, Richmond, Texas. This first version is a plain model:
real layout and terrain, simple houses.

## Play it locally

The game is static files with no build step. Serve the `web` folder and open it:

    python -m http.server --directory web 8000

Then go to http://localhost:8000. It needs an internet connection, because
Three.js loads from a CDN.

## Rebuild the neighborhood

    pip install -r pipeline/requirements.txt
    python pipeline/fetch.py
    python pipeline/build.py

`pipeline/area.json` sets the location and size. `fetch.py` downloads the open
data to `pipeline/cache` (about 330 MB, from a slow server), and `build.py` writes the files in `web/data`. For a
new place, also change the terrain tile and laser scan addresses in that file.

## What is real and what is estimated

- From open data: streets, paths, water, house outlines, terrain, tree
  positions, eave heights, roof pitch and upper storeys, all from 2024 scans.
- Estimated: driveways that nobody has mapped, and back fences. Roofs are drawn
  as simple hips, so gables and dormers are missing.

## Data credits

- Map data © OpenStreetMap contributors, through the Overture Maps Foundation,
  with heights from Microsoft. The data files in `web/data` are available under
  the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- Terrain and laser scans (2024): USGS 3D Elevation Program, public domain.
