"""Temporary single-source test map: one-shot emitters teleport around the player and fire rarely, so most sounds play alone."""
import json
from pathlib import Path
import unreal

SCRATCH = str(Path(__file__).resolve().parent)  # emitters.json from dump_emitters.py
MAP = "/Game/Scratch/Lvl_SoloTest"
KEEP = {"Footstep", "Noise", "Gunshot", "Door", "Explosion", "GlassBreak", "Alert", "Throw"}  # one-shots on the listener's plane

src = json.load(open(SCRATCH + r"\emitters.json", encoding="utf-8"))["emitters"]
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
if unreal.EditorAssetLibrary.does_asset_exist(MAP):
    unreal.EditorAssetLibrary.delete_asset(MAP)
les.new_level(MAP)

floor = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
floor.static_mesh_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane.Plane"))
floor.set_actor_scale3d(unreal.Vector(80, 80, 1))
eas.spawn_actor_from_class(unreal.PlayerStart, unreal.Vector(0, 0, 100))

cls = unreal.load_class(None, "/Script/SoundCompass.SoundTestEmitter")
made = []
for e in src:
    if e["category"] not in KEEP or not e["one_shots"]:
        continue
    a = eas.spawn_actor_from_class(cls, unreal.Vector(0, 0, 0))
    a.set_actor_label("Solo_" + e["category"])
    a.set_editor_property("sound_category", e["category"])
    a.set_editor_property("one_shot_sounds", [unreal.load_asset(p) for p in e["one_shots"]])
    a.set_editor_property("attenuation", unreal.load_asset(e["attenuation"]) if e["attenuation"] else None)
    a.set_editor_property("movement", unreal.SoundTestMovement.TELEPORT)
    a.set_editor_property("move_area_extent", unreal.Vector(1500, 1500, 0))
    a.set_editor_property("one_shot_interval", unreal.Vector2D(30, 40))
    made.append(e["category"])

les.save_current_level()
unreal.log("SOLO_MAP_DONE " + ",".join(made))
