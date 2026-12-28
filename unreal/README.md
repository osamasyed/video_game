# Unreal version

Builds one part of Aliana as an Unreal Engine 5.9 level. The first area is around
West Airport Boulevard and Novar Gardens, set in `pipeline/area-west-airport.json`:

    python pipeline/fetch.py pipeline/area-west-airport.json cache
    python pipeline/build.py pipeline/area-west-airport.json cache unreal/data

1. `pip install numpy shapely`, then `python unreal/export_meshes.py [data_dir]`.
   This writes `unreal/meshes`, which is not stored in Git. The default data
   folder is `unreal/data`.
2. In a project made from the First Person template, turn on the Python Editor
   Script Plugin and run `py "<path>/unreal/build_level.py"` in the console.

`python unreal/detail_houses.py Gowanhill` models one street's houses with windows,
doors, garages and trim, and lists its lawns, shrubs and trees in
`unreal/meshes/street.json`. Run it after the export and before the level build.
Those details are typical of the area, not copies of the real houses.

`python unreal/make_map.py` (needs pillow) draws the in-game GPS map into
`unreal/gps`.

The level uses the project's default character. Unseen walls keep the player
out of the water and inside the mapped area. `level.json` keeps every tree's
position and height, so the plain trees can be swapped for detailed ones.

Keep Megascans and other store assets out of this public repository.
