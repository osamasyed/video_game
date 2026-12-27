# Unreal version

Builds the Westmoor Club area as an Unreal Engine 5.9 level.

1. `pip install numpy shapely`, then `python unreal/export_meshes.py [data_dir]`.
   This writes `unreal/meshes`, which is not stored in Git. The default data
   folder is `web/data`.
2. In a project made from the Third Person template, turn on the Python Editor
   Script Plugin and run `py "<path>/unreal/build_level.py"` in the console.

The level uses the project's default character. Unseen walls keep the player
out of the water and inside the mapped area. `level.json` keeps every tree's
position and height, so the plain trees can be swapped for detailed ones.

Keep Megascans and other store assets out of this public repository.
