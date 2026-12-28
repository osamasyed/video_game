"""Build the walkable Aliana level inside the Unreal editor.

Run it in an open project based on the First Person template, with the Python
Editor Script Plugin on:

    py "C:/path/to/video_game/unreal/build_level.py"

Imports the files from unreal/meshes (see export_meshes.py), gives them plain
materials, and saves the level /Game/Aliana/L_Aliana. Running it again
replaces that level and its assets.
"""
import json
import math
from pathlib import Path

import unreal

MESHES = Path(__file__).resolve().parent / "meshes"
ROOT = "/Game/Aliana"
LEVEL = f"{ROOT}/L_Aliana"
NO_COLLISION = {"SM_Crowns", "SM_Water", "SM_Lamps"}
# Linear color and roughness for each material slot.
LOOK = {
    "Grass": (0.10, 0.17, 0.05, 0.95), "Road": (0.055, 0.056, 0.06, 0.9), "Walk": (0.50, 0.48, 0.43, 0.9),
    "Drive": (0.42, 0.40, 0.35, 0.9), "Pitch": (0.12, 0.22, 0.30, 0.8), "Play": (0.40, 0.27, 0.15, 0.95),
    "Pool": (0.05, 0.30, 0.40, 0.1), "Curb": (0.45, 0.43, 0.39, 0.9), "Fence": (0.26, 0.16, 0.09, 0.9),
    "Water": (0.02, 0.05, 0.06, 0.05), "DeckRoad": (0.10, 0.10, 0.11, 0.9), "DeckWalk": (0.45, 0.42, 0.37, 0.9),
    "DeckPier": (0.25, 0.17, 0.11, 0.9), "Bark": (0.10, 0.07, 0.05, 0.95), "Leaves": (0.07, 0.13, 0.03, 0.8),
    "Metal": (0.03, 0.03, 0.035, 0.5), "Limit": (1.0, 0.0, 0.0, 1.0),
    "Wall0": (0.55, 0.42, 0.32, 0.9), "Wall1": (0.42, 0.24, 0.17, 0.9), "Wall2": (0.50, 0.45, 0.38, 0.9),
    "Wall3": (0.36, 0.20, 0.15, 0.9), "Wall4": (0.58, 0.50, 0.40, 0.9), "Wall5": (0.45, 0.33, 0.25, 0.9),
    "Roof0": (0.10, 0.085, 0.075, 0.95), "Roof1": (0.075, 0.07, 0.068, 0.95),
    "Roof2": (0.13, 0.105, 0.085, 0.95), "Roof3": (0.09, 0.08, 0.075, 0.95),
    # Detailed houses from detail_houses.py.
    "Trim": (0.72, 0.68, 0.60, 0.6), "Glass": (0.015, 0.02, 0.025, 0.05), "Stone": (0.42, 0.36, 0.28, 0.9),
    "Concrete": (0.42, 0.41, 0.38, 0.9), "MailboxBrick": (0.36, 0.20, 0.15, 0.9),
    "Shingle0": (0.075, 0.065, 0.058, 0.95), "Shingle1": (0.06, 0.06, 0.062, 0.95), "Shingle2": (0.11, 0.09, 0.07, 0.95),
    "Door0": (0.10, 0.04, 0.02, 0.5), "Door1": (0.03, 0.025, 0.02, 0.5), "Door2": (0.14, 0.06, 0.025, 0.5),
    "Garage0": (0.62, 0.57, 0.48, 0.6), "Garage1": (0.50, 0.45, 0.37, 0.6),
}
BRICK = [(0.33, 0.13, 0.08), (0.42, 0.26, 0.16), (0.24, 0.08, 0.055), (0.52, 0.38, 0.26), (0.34, 0.18, 0.10)]
for number, color in enumerate(BRICK):
    LOOK[f"Brick{number}"] = (*color, 0.9)
    LOOK[f"Brick{number}Course"] = (*[0.8 * c for c in color], 0.9)

assets = unreal.EditorAssetLibrary
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
mesh_tools = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
tools = unreal.AssetToolsHelpers.get_asset_tools()


def make_material(name, look):
    material = tools.create_asset(f"M_{name}", f"{ROOT}/Materials", unreal.Material, unreal.MaterialFactoryNew())
    # Without this flag, saved Nanite meshes can fall back to the default material outside the editor.
    material.set_editor_property("used_with_nanite", True)
    edit = unreal.MaterialEditingLibrary
    color = edit.create_material_expression(material, unreal.MaterialExpressionConstant3Vector, -300, 0)
    color.set_editor_property("constant", unreal.LinearColor(*look[:3], 1.0))
    edit.connect_material_property(color, "", unreal.MaterialProperty.MP_BASE_COLOR)
    rough = edit.create_material_expression(material, unreal.MaterialExpressionConstant, -300, 200)
    rough.set_editor_property("r", look[3])
    edit.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(material)
    assets.save_loaded_asset(material)
    return material


def import_mesh(path):
    folder = f"{ROOT}/Meshes/{path.stem}"
    task = unreal.AssetImportTask()
    for key, value in {
        "filename": str(path), "destination_path": folder, "automated": True, "replace_existing": True, "save": True,
    }.items():
        task.set_editor_property(key, value)
    tools.import_asset_tasks([task])
    found = [assets.load_asset(p) for p in assets.list_assets(folder, recursive=True)]
    found = [a for a in found if isinstance(a, unreal.StaticMesh)]
    if len(found) != 1:
        raise RuntimeError(f"{path.name}: expected one mesh, imported {len(found)}")
    return found[0]


def read_axes(probe):
    """Find how the importer turned the axes, from a marker at map position (1, 2, 3.05)."""
    bounds = probe.get_bounding_box()
    middle = [(getattr(bounds.min, k) + getattr(bounds.max, k)) / 2 for k in "xyz"]
    axes = []
    for value in middle:
        source = min(range(3), key=lambda i: abs(abs(value) - (100, 200, 305)[i]))
        axes.append((source, 100 if value > 0 else -100))
    if sorted(a[0] for a in axes) != [0, 1, 2] or axes[2] != (2, 100):
        raise RuntimeError(f"Unexpected import scale or axes: marker at {middle}")
    return lambda point: unreal.Vector(*[point[i] * scale for i, scale in axes])


def finish_mesh(mesh, materials):
    for index, slot in enumerate(mesh.get_editor_property("static_materials")):
        name = str(slot.get_editor_property("material_slot_name")).removeprefix("M_")
        if name not in materials:
            raise RuntimeError(f"{mesh.get_name()}: no material for slot {name}")
        mesh.set_material(index, materials[name])
    solid = mesh.get_name() not in NO_COLLISION
    body = mesh.get_editor_property("body_setup")
    if body and solid:
        body.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    nanite = mesh.get_editor_property("nanite_settings")
    nanite.set_editor_property("enabled", mesh.get_name() != "SM_Water")
    if solid:
        # Collision uses the Nanite fallback mesh, so keep every triangle or walls and curbs get holes.
        nanite.set_editor_property("fallback_target", unreal.NaniteFallbackTarget.PERCENT_TRIANGLES)
        nanite.set_editor_property("fallback_percent_triangles", 1.0)
    mesh_tools.set_nanite_settings(mesh, nanite, apply_changes=True)
    assets.save_loaded_asset(mesh)


def place(mesh):
    actor = actors.spawn_actor_from_object(mesh, unreal.Vector(0, 0, 0))
    name = mesh.get_name()
    actor.set_actor_label(name.removeprefix("SM_"))
    part = actor.static_mesh_component
    part.set_mobility(unreal.ComponentMobility.STATIC)
    if name in NO_COLLISION:
        # The profile is what is saved. set_collision_enabled alone is lost when play starts.
        part.set_collision_profile_name("NoCollision")
    if name == "SM_Limits":
        actor.set_actor_hidden_in_game(True)
        part.set_visibility(False)
        # Stop the walker but not the camera.
        part.set_collision_response_to_channel(unreal.CollisionChannel.ECC_CAMERA, unreal.CollisionResponseType.ECR_IGNORE)


def light_level():
    up = unreal.Vector(0, 0, 0)
    sun = actors.spawn_actor_from_class(unreal.DirectionalLight, up, unreal.Rotator(roll=0, pitch=-42, yaw=35))
    light = sun.light_component
    light.set_mobility(unreal.ComponentMobility.MOVABLE)
    light.set_editor_property("atmosphere_sun_light", True)
    light.set_intensity(75000)
    actors.spawn_actor_from_class(unreal.SkyAtmosphere, up)
    sky = actors.spawn_actor_from_class(unreal.SkyLight, up)
    sky.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sky.light_component.set_editor_property("real_time_capture", True)
    fog = actors.spawn_actor_from_class(unreal.ExponentialHeightFog, up)
    fog.component.set_editor_property("fog_density", 0.004)


def main():
    files = sorted(MESHES.glob("SM_*.glb"))
    if not files:
        raise RuntimeError(f"No meshes in {MESHES}. Run export_meshes.py first.")
    info = json.loads((MESHES / "level.json").read_text(encoding="utf-8"))
    # The editor will not delete a level it has loaded, so empty an existing one and use it again.
    if assets.does_asset_exist(LEVEL):
        if not levels.load_level(LEVEL):
            raise RuntimeError(f"Could not open {LEVEL}")
        actors.destroy_actors(actors.get_all_level_actors())
        levels.save_current_level()
    elif not levels.new_level(LEVEL):
        raise RuntimeError(f"Could not create {LEVEL}")
    for old in (f"{ROOT}/Meshes", f"{ROOT}/Materials"):
        if assets.does_directory_exist(old):
            assets.delete_directory(old)
    materials = {name: make_material(name, look) for name, look in LOOK.items()}
    meshes = {path.stem: import_mesh(path) for path in files}
    to_unreal = read_axes(meshes.pop("SM_Probe"))
    for mesh in meshes.values():
        finish_mesh(mesh, materials)
        place(mesh)
    light_level()
    start = to_unreal(info["start"]) + unreal.Vector(0, 0, 120)
    ahead = to_unreal([*info["heading"], 0])
    yaw = math.degrees(math.atan2(ahead.y, ahead.x))
    actors.spawn_actor_from_class(unreal.PlayerStart, start, unreal.Rotator(roll=0, pitch=0, yaw=yaw))
    levels.save_current_level()
    unreal.log(f"Built {info['name']}: {len(meshes)} meshes, start at {start}")


main()
