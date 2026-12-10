"""List every SoundWave / SoundCue asset under /Game with its duration (run in the UE editor's Python commandlet)."""
import json
from pathlib import Path
import unreal

OUT = str(Path(__file__).resolve().parents[1] / "ue_sounds.json")
reg = unreal.AssetRegistryHelpers.get_asset_registry()
rows = []
for cls in ("SoundWave", "SoundCue"):
    flt = unreal.ARFilter(class_paths=[unreal.TopLevelAssetPath("/Script/Engine", cls)], package_paths=["/Game"], recursive_paths=True)
    for a in reg.get_assets(flt):
        path = str(a.package_name)
        dur = None
        try:
            dur = unreal.load_asset(path).get_editor_property("duration")
        except Exception:
            pass
        rows.append({"type": cls, "path": path, "duration": dur})
json.dump(sorted(rows, key=lambda r: r["path"]), open(OUT, "w", encoding="utf-8"), indent=1)
unreal.log(f"LIST_SOUNDS_DONE {len(rows)}")
