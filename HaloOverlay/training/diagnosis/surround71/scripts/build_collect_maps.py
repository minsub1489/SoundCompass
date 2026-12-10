"""Two temporary maps for collecting labelled game-rendered clips: /Game/Scratch/Lvl_Collect_Train and _Test.

One teleporting one-shot emitter per sound family; families are split between the maps so no asset (or a variant of
it, e.g. Footstep_Wood_1..6) is in both. The emitter category is what UE's ground truth reports; head classes the
overlay lacks borrow overlay class names no asset here uses (see CODE), and cut_clips.py maps them back.
"""
import json
from pathlib import Path
import unreal

A = "/Game/SoundTest/Audio/OneShots/"
ATT = "/Game/SoundTest/Attenuation/ATT_SoundTest_"
CODE = {"MetalHit": "Reload", "Whoosh": "Throwable", "Hiss": "Fire"}  # head class -> overlay name used as its code
# head class, attenuation, [assets] per family; split "train" or "test"
FAMILIES = [
    ("train", "Gunshot", "Gunshot", ["Gunshots/SW_Gun_Auto_AK47_LongBurst", "Gunshots/SW_Gun_Auto_AK47_ShortBurst",
                                     "Gunshots/SW_Gun_Auto_PPSh_Burst", "Gunshots/SW_Gun_Auto_SMG_M45_Burst"]),
    ("train", "Gunshot", "Gunshot", ["Gunshots/SW_Gun_Revolver_SW642"]),
    ("train", "Gunshot", "Gunshot", ["Gunshots/SW_Gun_Rifle_AR15", "Gunshots/SW_Gun_Rifle_MosinNagant"]),
    ("test", "Gunshot", "Gunshot", ["Gunshots/SW_Gun_Pistol_1911", "Gunshots/SW_Gun_Pistol_WaltherPPQ"]),
    ("test", "Gunshot", "Gunshot", ["Gunshots/SW_Gun_Shotgun_Model12"]),
    ("train", "Explosion", "Explosion", ["Explosions/SW_Explosion_Bomb"]),
    ("train", "Explosion", "Explosion", ["Explosions/SW_Explosion_Heavy"]),
    ("train", "Explosion", "Explosion", ["Explosions/SW_Explosion_Large"]),
    ("train", "Explosion", "Explosion", ["Explosions/SW_Explosion_MediumBlast"]),
    ("test", "Explosion", "Explosion", ["Explosions/SW_Explosion_Grenade"]),
    ("test", "Explosion", "Explosion", ["Explosions/SW_Explosion_Distant"]),
    ("train", "Footstep", "Footstep", [f"Footsteps/SW_Footstep_Concrete_{i}" for i in range(1, 7)]),
    ("train", "Footstep", "Footstep", [f"Footsteps/SW_Footstep_Gravel_{i}" for i in range(1, 7)]),
    ("train", "Footstep", "Footstep", [f"Footsteps/SW_Footstep_Heels_{i}" for i in range(1, 7)]),
    ("test", "Footstep", "Footstep", [f"Footsteps/SW_Footstep_Wood_{i}" for i in range(1, 7)]),
    ("train", "GlassBreak", "Noise", ["Glass/SW_Glass_Break_1", "Glass/SW_Glass_Break_2"]),
    ("train", "GlassBreak", "Noise", ["Throwables/SW_Throw_BottleShatter"]),
    ("test", "GlassBreak", "Noise", ["Glass/SW_Glass_Break_3", "Glass/SW_Glass_Break_4"]),
    ("train", "Door", "Noise", ["Door/SW_DoorOpen"]),
    ("test", "Door", "Noise", ["Door/SW_DoorClose"]),
    ("train", "Item", "Noise", ["Items/SW_Item_Bandage_1", "Items/SW_Item_Bandage_2"]),
    ("test", "Item", "Noise", ["Items/SW_Item_Medkit_1", "Items/SW_Item_Medkit_2"]),
    ("train", "Dog", "Noise", [f"Noise/SW_DogBark_Big_{i}" for i in range(1, 5)]),
    ("test", "Dog", "Noise", ["Noise/SW_DogBark_1"]),
    ("test", "Alarm", "Noise", ["Noise/SW_FireAlarmBell"]),
    ("train", "Impact", "Noise", ["Upstairs/SW_Upstairs_BallBounce"]),
    ("train", "Impact", "Noise", ["Upstairs/SW_Upstairs_FurnitureMove"]),
    ("train", "Impact", "Noise", ["Upstairs/SW_Upstairs_Hammering"]),
    ("train", "Impact", "Noise", ["Upstairs/SW_Upstairs_Stomping"]),
    ("train", "Impact", "Noise", ["Upstairs/SW_Upstairs_TableMove"]),
    ("test", "Impact", "Noise", ["Upstairs/SW_Upstairs_Thud"]),
    ("test", "Impact", "Noise", ["Upstairs/SW_Upstairs_ChairScrape"]),
    ("train", "MetalHit", "Noise", [f"Throwables/SW_Throw_Bounce_{i}" for i in range(1, 4)]),
    ("test", "MetalHit", "Noise", ["Throwables/SW_Throw_PinPull"]),
    ("train", "Whoosh", "Noise", ["Throwables/SW_Throw_Whoosh"]),
    ("test", "Whoosh", "Noise", ["Throwables/SW_Throw_FireWhoosh"]),
    ("test", "Hiss", "Noise", ["Throwables/SW_Throw_SmokeHiss"]),
]
# About one sound every 2.5 s per map, whatever its number of emitters.
RATE_S = 2.5

les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
cls = unreal.load_class(None, "/Script/SoundCompass.SoundTestEmitter")
for split in ("train", "test"):
    path = f"/Game/Scratch/Lvl_Collect_{split.capitalize()}"
    fams = [f for f in FAMILIES if f[0] == split]
    les.new_level(path)
    floor = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
    floor.static_mesh_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane.Plane"))
    floor.set_actor_scale3d(unreal.Vector(80, 80, 1))
    eas.spawn_actor_from_class(unreal.PlayerStart, unreal.Vector(0, 0, 100))
    mean = RATE_S * len(fams)
    for k, (_, head_cls, att, assets) in enumerate(fams):
        a = eas.spawn_actor_from_class(cls, unreal.Vector(0, 0, 0))
        a.set_actor_label(f"Collect_{k:02d}_{head_cls}")
        a.set_editor_property("sound_category", CODE.get(head_cls, head_cls))
        a.set_editor_property("one_shot_sounds", [unreal.load_asset(A + p) for p in assets])
        a.set_editor_property("attenuation", unreal.load_asset(f"{ATT}{att}"))
        a.set_editor_property("movement", unreal.SoundTestMovement.TELEPORT)
        a.set_editor_property("move_area_extent", unreal.Vector(1500, 1500, 0))
        a.set_editor_property("one_shot_interval", unreal.Vector2D(0.8 * mean, 1.2 * mean))
    les.save_current_level()
    unreal.log(f"COLLECT_MAP_DONE {path} emitters={len(fams)} mean_interval={mean:.0f}s")

json.dump({"families": FAMILIES, "code": CODE}, open(Path(__file__).resolve().parents[1] / "collect_families.json", "w"), indent=1)
