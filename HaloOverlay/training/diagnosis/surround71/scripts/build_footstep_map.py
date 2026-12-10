"""Build a footstep-only collection map: three teleporting emitters, one per training surface.

Wood is left out on purpose: collect_test already holds it out, so the game head is scored on an unseen surface.
Run in the UE editor's Python (commandlet or editor console), then record /Game/Scratch/Lvl_FootstepTest with
record_loopback.py + HaloOverlay/tools/record.py and cut with cut_map_clips.py.
"""
import unreal

MAP = "/Game/Scratch/Lvl_FootstepTest"
A = "/Game/SoundTest/Audio/OneShots/Footsteps/"
ATT = "/Game/SoundTest/Attenuation/ATT_SoundTest_Footstep"
SURFACES = {
    "Concrete": [f"SW_Footstep_Concrete_{i}" for i in range(1, 7)],
    "Gravel": [f"SW_Footstep_Gravel_{i}" for i in range(1, 7)],
    "Heels": [f"SW_Footstep_Heels_{i}" for i in range(1, 7)],
}

les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
les.new_level(MAP)
floor = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
floor.static_mesh_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane.Plane"))
floor.set_actor_scale3d(unreal.Vector(80, 80, 1))
eas.spawn_actor_from_class(unreal.PlayerStart, unreal.Vector(0, 0, 100))
cls = unreal.load_class(None, "/Script/SoundCompass.SoundTestEmitter")
for name, assets in SURFACES.items():
    a = eas.spawn_actor_from_class(cls, unreal.Vector(0, 0, 0))
    a.set_actor_label("Footstep_" + name)
    a.set_editor_property("sound_category", "Footstep")
    a.set_editor_property("one_shot_sounds", [unreal.load_asset(A + p) for p in assets])
    a.set_editor_property("attenuation", unreal.load_asset(ATT))
    a.set_editor_property("movement", unreal.SoundTestMovement.TELEPORT)
    a.set_editor_property("move_area_extent", unreal.Vector(1500, 1500, 0))
    a.set_editor_property("one_shot_interval", unreal.Vector2D(2.5, 3.5))
les.save_current_level()
unreal.log("FOOTSTEP_MAP_DONE " + ",".join(SURFACES))
