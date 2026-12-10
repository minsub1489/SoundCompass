import json
from pathlib import Path
import unreal

unreal.EditorLoadingAndSavingUtils.load_map("/Game/SoundTest/Lvl_HaloTest")
world = unreal.EditorLevelLibrary.get_editor_world()
cls = unreal.load_class(None, "/Script/SoundCompass.SoundTestEmitter")
out = []
for a in unreal.GameplayStatics.get_all_actors_of_class(world, cls):
    def name(o):
        return o.get_path_name() if o else None
    out.append({
        "actor": a.get_actor_label(),
        "category": str(a.get_editor_property("sound_category")),
        "loop": name(a.get_editor_property("loop_sound")),
        "one_shots": [name(s) for s in a.get_editor_property("one_shot_sounds")],
        "footsteps": [name(s) for s in a.get_editor_property("footstep_sounds")],
        "attenuation": name(a.get_editor_property("attenuation")),
        "movement": str(a.get_editor_property("movement")),
        "volume": a.get_editor_property("volume"),
    })
starts = [s.get_actor_location() for s in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.PlayerStart)]
gm = world.get_world_settings().get_editor_property("default_game_mode")
path = str(Path(__file__).resolve().parent / "emitters.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump({"emitters": out, "player_starts": [[p.x, p.y, p.z] for p in starts], "game_mode_override": name(gm) if gm else None}, f, indent=1)
unreal.log("DUMP_DONE")
